//! Refrigerant loops of a model: built from the `ref_*` components, solved at every study step with
//! the temperatures of the thermal network and the speeds of Chrono shafts, coupled back through the
//! heat flows of the heat exchangers (implicit conductance to the thermal nodes) and the compressor
//! torques.

use super::ahri;
use super::cycle::{Arr, Compressor, CycleCache, Elem, EtaV, HiClosure, Hx, Ihx, Loop, Sec, VMode, Valve};
use super::dynamic::{DynSpec, Dynamic, ElemSpec};
use super::eev::{Charact, Eev};
use super::frost::CoilRt;
use super::hxgeom::Geom;
use super::{
    RefAccumulatorParams, RefCompressorParams, RefHxGeomParams, RefIhxParams, RefReceiverParams, RefValveParams, Role,
    fluid, topology,
};
use crate::assemble::{Ctx, Probe};
use crate::model::{FnSpec, Project, StudyKind};
use crate::params::P;
use crate::result::{Curve, CurveDomain};
use crate::run::CaseResult;
use std::collections::HashMap;
use std::f64::consts::PI;

mod power;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Drive {
    Speed,
    Thermostat,
    Shaft,
}

pub struct LoopRt {
    pub lp: Loop,
    drive: Drive,
    rpm: FnSpec,
    rpm_on: f64,
    rpm_static: f64,
    t_cut_in: f64,
    t_cut_out: f64,
    sensor: Option<usize>,
    tau: f64,
    n_eff: f64,
    on: bool,
    /// (Chrono shaft, torque item)
    shaft: Option<(i32, i32)>,
    p_set: Option<FnSpec>,
    // integrals over the run
    e_cool: f64,
    e_heat: f64,
    e_in: f64,
    t_on: f64,
    t_total: f64,
    /// p–h path of the last running state
    diagram: Vec<(f64, f64)>,
    /// dynamic loop (Transient study); None: quasi-steady
    dynamic: Option<Box<Dynamic>>,
    /// per heat exchanger, the heat balance with the thermal network
    settle: Vec<Settle>,
    /// moist-air coils on the evaporators of the loop
    coils: Vec<CoilRt>,
    /// superheat setpoint of an electronic expansion valve over time
    sh_fn: Option<FnSpec>,
    /// last converged quasi-steady cycle inputs and unscaled solution snapshot
    cycle_cache: Option<CycleCache>,
}

/// Energy bookkeeping of one heat exchanger against its thermal node. The node takes its heat in an
/// implicit step, so over a step it gives a little more or less than the refrigerant received; the
/// difference is handed back in the next step.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Settle {
    /// heat into the refrigerant [W] handed to the thermal node in the last published step, and that step's length [s] (0: none)
    q: f64,
    dt: f64,
    /// energy the node still owes the refrigerant [J]
    debt: f64,
    /// cumulative thermal energy [J] and elapsed thermal time [s] at the previous settlement
    th_e_prev: f64,
    th_t_prev: f64,
    /// multi-rate macro-step accumulators when refrigerant substeps run before thermal advances:
    /// time-weighted integrals of sensible heat [J], conductance [J/K], g·T_sec [J], and duration [s]
    acc_e: f64,
    acc_g: f64,
    acc_gtsec: f64,
    acc_dt: f64,
}

/// Speeds [rpm] between which a quasi-steady shaft-driven compressor spins up: it does not pump below
/// the lower one, and its flow, heat flows and power are those of the cycle solved at the upper one
/// times a smooth ramp in between.
const SPIN_LO: f64 = 150.0;
const SPIN_HI: f64 = 300.0;

fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Refrigerant loops of a model.
pub struct RefRt {
    pub loops: Vec<LoopRt>,
    /// power cycles (loops owned by a feed pump)
    power: Vec<power::PowerRt>,
    pub out: Vec<f64>,
    /// models without Chrono parts (refrigerant, thermal and circuit components only)
    pub pure: bool,
    warnings: Vec<String>,
    n_warn: usize,
    solves: usize,
    saved_fn: HashMap<(String, String), FnSpec>,
    live_locked: std::collections::HashSet<(String, String)>,
}

fn ctxe(name: &str) -> impl Fn(String) -> String + '_ {
    move |e| if e.starts_with(name) { e } else { format!("{name}: {e}") }
}

/// Builds the loops; None when the model has no refrigerant components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<RefRt>, String> {
    if !project.components.iter().any(|c| super::is_refrig(&c.kind)) {
        return Ok(None);
    }
    let topo = topology(project).map_err(|(id, m)| match id.and_then(|i| project.comp(i)) {
        Some(c) => format!("{}: {m}", c.name),
        None => m,
    })?;
    let gs = cx.ground_shaft_id();
    let nets = project
        .components
        .iter()
        .any(|c| c.kind == "th_moist_coil")
        .then(|| crate::thermal_net::HeatNets::new(project));
    let mut loops = vec![];
    let mut dyn_specs: Vec<Option<(DynSpec, Vec<ElemSpec>)>> = vec![];
    for t in topo.iter().filter(|t| !t.power) {
        let cc = project.comp(t.comp).ok_or("missing compressor")?;
        let p = P { comp: cc, project, case };
        let ce = ctxe(&cc.name);
        let cp_p = RefCompressorParams::try_read(&p).map_err(&ce)?;
        let fl = fluid::fluid(&cp_p.fluid).map_err(&ce)?;
        let eta_v = if cp_p.eta_v_mode == "Constant" {
            EtaV::Const(cp_p.eta_v)
        } else {
            EtaV::Clearance(cp_p.clearance, cp_p.n_poly, cp_p.eta_v_k)
        };
        let map = if cp_p.perf == super::PERF[1] {
            Some(ahri::Map {
                mdot: ahri::parse_coeffs(&cp_p.ahri_m).map_err(|m| ce(format!("mass flow coefficients: {m}")))?,
                power: ahri::parse_coeffs(&cp_p.ahri_p).map_err(|m| ce(format!("power coefficients: {m}")))?,
                imperial: cp_p.ahri_units == super::AHRI_UNITS[1],
                n_rated: cp_p.ahri_rpm.max(1.0),
                superheat: cp_p.ahri_sh.max(0.0),
                correct: cp_p.ahri_corr,
                f_corr: 0.75,
                scale: cp_p.ahri_scale.max(1e-6),
            })
        } else {
            None
        };
        let disp = cp_p.disp * 1e-6;
        if disp <= 0.0 {
            return Err(ce("compressor displacement must be positive".into()));
        }
        let comp = Compressor {
            comp: cc.name.clone(),
            disp,
            eta_v,
            eta_is: cp_p.eta_is.clamp(0.05, 1.0),
            map,
            eta_is_now: 0.0,
            f_loss: cp_p.f_loss.clamp(0.0, 0.9),
            eta_motor: cp_p.eta_motor.clamp(0.05, 1.0),
            n: 0.0,
            mdot: 0.0,
            p_shaft: 0.0,
            torque: 0.0,
            eta_v_now: 0.0,
            dis: None,
            suc: None,
        };
        let closure = if cp_p.closure == "Refrigerant charge" {
            HiClosure::Charge(cp_p.charge)
        } else {
            HiClosure::Subcool(cp_p.subcool)
        };
        let mut seq = vec![];
        let mut hxs: Vec<Hx> = vec![];
        let mut receivers = vec![];
        let mut accums = vec![];
        let mut ihx: Vec<Ihx> = vec![];
        let mut ihx_idx: HashMap<u32, usize> = HashMap::new();
        let mut valve: Option<Valve> = None;
        let mut p_set = None;
        let mut sh_fn: Option<FnSpec> = None;
        let mut coils: Vec<CoilRt> = vec![];
        let (mut bulb, mut last_cond) = (None, None);
        let mut elems: Vec<ElemSpec> = vec![];
        let (mut tau_s, mut kp, mut ti, mut bleed) = (0.0, 0.0, 60.0, 0.0);
        for (id, role) in &t.seq {
            let c = project.comp(*id).ok_or("missing component")?;
            let q = P { comp: c, project, case };
            let e = ctxe(&c.name);
            let z = q.num("elevation").map_err(&e)?;
            let mut ihx_eps = 0.5;
            elems.push(match role {
                Role::Turbine => return Err(e("a turbine belongs in a power cycle (feed pump loop)".into())),
                Role::Valve => ElemSpec { z, ..ElemSpec::default() },
                Role::Receiver => {
                    let rp = RefReceiverParams::try_read(&q).map_err(&e)?;
                    ElemSpec {
                        dp: rp.dp.max(0.0),
                        dp_mdot: rp.dp_mdot.max(0.0),
                        dp_rho: rp.dp_rho.max(0.0),
                        vol: rp.vol.max(1e-4) * 1e-3,
                        cw: rp.cw.max(0.0),
                        fill: rp.fill.clamp(0.0, 0.95),
                        z: rp.elevation,
                    }
                }
                Role::Accum => {
                    let ap = RefAccumulatorParams::try_read(&q).map_err(&e)?;
                    ElemSpec {
                        dp: ap.dp.max(0.0),
                        dp_mdot: ap.dp_mdot.max(0.0),
                        dp_rho: ap.dp_rho.max(0.0),
                        vol: ap.vol.max(1e-4) * 1e-3,
                        cw: ap.cw.max(0.0),
                        fill: 0.0,
                        z: ap.elevation,
                    }
                }
                Role::IhxHot | Role::IhxCold => {
                    let ip = RefIhxParams::try_read(&q).map_err(&e)?;
                    ihx_eps = ip.eps;
                    ElemSpec {
                        dp: ip.dp.max(0.0),
                        dp_mdot: ip.dp_mdot.max(0.0),
                        dp_rho: ip.dp_rho.max(0.0),
                        vol: ip.vol.max(1e-4) * 1e-3,
                        // the wall of an internal heat exchanger is shared by its two sides
                        cw: ip.cw.max(0.0) * 0.5,
                        fill: 0.0,
                        z: ip.elevation,
                    }
                }
                Role::Hx => ElemSpec {
                    dp: q.num("dp").map_err(&e)?.max(0.0),
                    dp_mdot: q.num("dp_mdot").map_err(&e)?.max(0.0),
                    dp_rho: q.num("dp_rho").map_err(&e)?.max(0.0),
                    vol: 0.0,
                    cw: q.num("cw").map_err(&e)?.max(0.0),
                    fill: 0.0,
                    z,
                },
            });
            match role {
                Role::Hx => {
                    let evap = c.kind == "ref_evaporator";
                    hxs.push(make_hx(c, &q, evap, thermal)?);
                    let i = hxs.len() - 1;
                    // a Moist-Air Coil on the heat node of this evaporator adds the humidity, frost and defrost
                    if evap && let (Some(nt), Some(net)) = (&nets, nets.as_ref().and_then(|n| n.net(c.id, "heat"))) {
                        for m in project
                            .components
                            .iter()
                            .filter(|m| m.kind == "th_moist_coil" && nt.net(m.id, "air") == Some(net))
                        {
                            let cp = q.num("cp").map_err(&e)?.max(1.0);
                            coils.push(CoilRt::new(&P { comp: m, project, case }, i, hxs[i].ua, cp)?);
                        }
                    }
                    if evap && valve.is_some() {
                        bulb = Some(i);
                    }
                    if !evap && valve.is_none() {
                        last_cond = Some(i);
                    }
                    seq.push(Elem::Hx(i));
                }
                Role::Turbine => return Err(e("a turbine belongs in a power cycle (feed pump loop)".into())),
                Role::Valve => {
                    let vp = RefValveParams::try_read(&q).map_err(&e)?;
                    let mode = match vp.mode.as_str() {
                        m if m.starts_with("Fixed") => VMode::Orifice(vp.cda.max(0.0) * 1e-6),
                        m if m.starts_with("High") => {
                            let f = vp.p_set.clone();
                            p_set = Some(f.clone());
                            VMode::HighP(f)
                        }
                        m if m == super::VALVES[3] => {
                            let f = vp.sh_set.clone();
                            let v0 = f.eval(0.0);
                            sh_fn = Some(f);
                            VMode::Txv(v0)
                        }
                        _ => VMode::Txv(vp.superheat),
                    };
                    let eev = if vp.mode == super::VALVES[3] {
                        Some(Eev {
                            cda_max: vp.cda_max.max(1e-6) * 1e-6,
                            steps: vp.steps.max(1.0),
                            rate: vp.step_rate.max(1e-3),
                            charact: if vp.charact == super::EEV_CHARACT[1] {
                                Charact::EqualPct(vp.rangeability.max(1.5))
                            } else {
                                Charact::Linear
                            },
                            pos_min: vp.pos_min.clamp(0.0, 0.5),
                            sh_set: vp.sh_set,
                        })
                    } else {
                        None
                    };
                    match &mode {
                        VMode::Txv(_) => (tau_s, kp) = (vp.tau_s.max(0.0), vp.kp.max(0.0)),
                        VMode::HighP(_) => kp = vp.kp_p.max(0.0),
                        VMode::Orifice(_) => {}
                    }
                    if !matches!(mode, VMode::Orifice(_)) {
                        (ti, bleed) = (vp.ti.max(1e-3), vp.bleed.max(0.0) * 1e-6);
                    }
                    let p0 = p_set.as_ref().map(|f| f.eval(0.0)).unwrap_or(0.0);
                    valve =
                        Some(Valve { comp: c.name.clone(), mode, p_set: p0, inlet: None, outlet: None, cda: 0.0, eev });
                    seq.push(Elem::Valve);
                }
                Role::Receiver => {
                    receivers.push((c.name.clone(), None));
                    seq.push(Elem::Receiver(receivers.len() - 1));
                }
                Role::Accum => {
                    accums.push((c.name.clone(), None));
                    seq.push(Elem::Accum(accums.len() - 1));
                }
                Role::IhxHot | Role::IhxCold => {
                    let k = *ihx_idx.entry(c.id).or_insert_with(|| {
                        ihx.push(Ihx {
                            comp: c.name.clone(),
                            eps: ihx_eps.clamp(0.0, 1.0),
                            q: 0.0,
                            hot_in: (0.0, 0.0),
                            cold_in: (0.0, 0.0),
                        });
                        ihx.len() - 1
                    });
                    seq.push(if *role == Role::IhxHot { Elem::IhxHot(k) } else { Elem::IhxCold(k) });
                }
            }
        }
        let valve = valve.ok_or_else(|| ce("the loop has no expansion valve".into()))?;
        let drive = match cp_p.drive.as_str() {
            d if d.starts_with("Thermostat") => Drive::Thermostat,
            d if d.starts_with("Shaft") => Drive::Shaft,
            _ => Drive::Speed,
        };
        let sensor = match (drive, thermal.as_mut()) {
            (Drive::Thermostat, Some(th)) => th.ext_attach(cc.id, "sensor").map_err(&ce)?,
            _ => None,
        };
        if drive == Drive::Thermostat && sensor.is_none() {
            return Err(ce("the thermostat drive needs the 'sensor' interface wired to a thermal node".into()));
        }
        let shaft = match (drive, shaft_interfaces.get(&(cc.id, "shaft".to_string()))) {
            (Drive::Shaft, Some(&sid)) if Some(sid) != gs => {
                // the reaction of the compressor torque: the ground, or the body wired to 'housing' (casing)
                let g = cx.reaction_shaft(cc.id, "housing", cp_p.housing_axis).map_err(&ce)?;
                let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
                Some((sid, item))
            }
            (Drive::Shaft, _) => return Err(ce("the shaft drive needs a shaft wired to the 'shaft' interface".into())),
            _ => None,
        };
        let nhx = hxs.len();
        let lp = Loop {
            fluid: fl,
            comp,
            seq,
            hxs,
            valve,
            receivers,
            accums,
            ihx,
            closure,
            bulb,
            last_cond,
            x: vec![],
            started: false,
            p_low: 0.0,
            p_high: 0.0,
            residual: 0.0,
            iterations: 0,
            charge: 0.0,
            comp_path: vec![],
        };
        lp.check_closures().map_err(&ce)?;
        // gravity of the Run Setup on the refrigerant (static head between the elevations)
        let g = if cp_p.gravity { project.study.gravity.iter().map(|g| g * g).sum::<f64>().sqrt() } else { 0.0 };
        let z_comp = cp_p.elevation;
        let spec = if project.study.kind == StudyKind::Transient && cp_p.model != super::MODELS[1] {
            Some(DynSpec {
                start_running: cp_p.start == super::STARTS[1],
                leak: cp_p.leak.max(0.0) * 1e-6,
                h_max: cp_p.max_step.max(1e-4),
                tau: tau_s,
                kp,
                ti,
                bleed,
                g,
                z_comp,
            })
        } else {
            if g > 0.0 && elems.iter().any(|e| e.z != z_comp) {
                cx.log.push(format!("warning: {}: the elevations (static head) act in the dynamic Transient model only; the quasi-steady cycle ignores them", cc.name));
            }
            None
        };
        dyn_specs.push(spec.map(|s| (s, elems)));
        loops.push(LoopRt {
            lp,
            drive,
            rpm: cp_p.rpm,
            rpm_on: cp_p.rpm_on,
            rpm_static: cp_p.rpm_static,
            t_cut_in: cp_p.t_cut_in,
            t_cut_out: cp_p.t_cut_out,
            sensor,
            tau: cp_p.tau.max(0.0),
            n_eff: 0.0,
            on: false,
            shaft,
            p_set,
            e_cool: 0.0,
            e_heat: 0.0,
            e_in: 0.0,
            t_on: 0.0,
            t_total: 0.0,
            diagram: vec![],
            dynamic: None,
            settle: vec![Settle::default(); nhx],
            coils,
            sh_fn,
            cycle_cache: None,
        });
    }
    let mut power = vec![];
    for t in topo.iter().filter(|t| t.power) {
        power.push(power::build(cx, project, case, t, shaft_interfaces, thermal)?);
    }
    let pure = project.components.iter().all(|c| {
        super::is_refrig(&c.kind)
            || crate::thermal_net::is_thermal(&c.kind)
            || crate::circuit::is_circuit(&c.kind)
            || crate::control::is_control(&c.kind)
    });
    let mut rt = RefRt {
        loops,
        power,
        out: vec![],
        pure,
        warnings: vec![],
        n_warn: 0,
        solves: 0,
        saved_fn: HashMap::new(),
        live_locked: std::collections::HashSet::new(),
    };
    // initial state
    let transient = project.study.kind == StudyKind::Transient;
    for l in rt.loops.iter_mut() {
        if l.drive == Drive::Thermostat {
            let t = thermal.as_ref().zip(l.sensor).map(|(th, i)| th.ext_temp(i)).unwrap_or(293.15);
            l.on = t > l.t_cut_out;
        }
        l.n_eff =
            if l.tau > 0.0 && transient { 0.0 } else { l.command(cx_speed(&mut cx.sim, l.shaft), 0.0, !transient) };
    }
    for (l, spec) in rt.loops.iter_mut().zip(dyn_specs) {
        let Some((spec, mut elems)) = spec else { continue };
        l.inputs(thermal.as_ref(), 0.0);
        // a loop that starts running starts at speed
        if spec.start_running {
            l.n_eff = l.command(cx_speed(&mut cx.sim, l.shaft), 0.0, false);
        }
        // design cycle: the steady cycle at the inputs of t = 0 and the design speed
        l.lp.comp.n = l.design_speed(spec.start_running, project.study.t_end);
        let r = l.lp.solve();
        if r > 5e-3 {
            rt.warnings.push(format!("{}: the design cycle that sizes the dynamic model did not converge (residual {r:.2e}{}); check the charge, pressure drops and flow areas against the results", l.lp.comp.comp, l.lp.hint()));
            rt.n_warn += 1;
        }
        // tube and fin geometry: the pressure drop of the pass at the design flow and states
        for (e, s) in l.lp.seq.iter().zip(elems.iter_mut()) {
            if let Elem::Hx(i) = *e
                && let Some(g) = &l.lp.hxs[i].geo
                && l.lp.comp.mdot > 0.0
            {
                s.dp = g.pressure_drop(&l.lp.fluid, &l.lp.hxs[i].path, l.lp.comp.mdot);
                s.dp_mdot = l.lp.comp.mdot;
                s.dp_rho = 0.0;
            }
        }
        for (e, s) in l.lp.seq.iter().zip(&elems) {
            if !matches!(e, Elem::Valve) && s.dp > 0.25 * l.lp.p_low {
                cx.log.push(format!("warning: {}: a rated pressure drop of {:.1} kPa is large against the low pressure of the design cycle ({:.1} kPa)", l.lp.comp.comp, s.dp / 1e3, l.lp.p_low / 1e3));
                break;
            }
        }
        let d = Dynamic::new(&l.lp, &elems, spec)?;
        cx.log.push(format!(
            "{}: dynamic refrigerant loop, {} control volumes, charge {:.4} kg",
            l.lp.comp.comp,
            d.volumes(),
            d.charge
        ));
        l.dynamic = Some(Box::new(d));
    }
    rt.update(&mut cx.sim, thermal.as_mut(), 0.0, None, !transient, true)?;
    let labels = rt.labels();
    rt.outputs();
    for (i, (c, n, u)) in labels.into_iter().enumerate() {
        cx.ch(&c, &n, &u, Probe::Refrig(i));
    }
    for l in &rt.loops {
        cx.log.push(format!(
            "refrigerant loop {} ({}): {} element(s), {} heat exchanger(s), {}",
            l.lp.comp.comp,
            l.lp.fluid.name,
            l.lp.seq.len(),
            l.lp.hxs.len(),
            if l.dynamic.is_some() || l.lp.running() {
                format!("initial state p_low = {:.3} bar, p_high = {:.3} bar", l.lp.p_low / 1e5, l.lp.p_high / 1e5)
            } else {
                "compressor stopped at t = 0".into()
            }
        ));
    }
    Ok(Some(rt))
}

/// Heat exchanger `c` of a loop (`evap`: an evaporator), with its secondary side, thermal-network coupling and
/// tube-and-fin geometry read from its attributes `q`.
fn make_hx(
    c: &crate::model::Component,
    q: &P,
    evap: bool,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Hx, String> {
    let e = ctxe(&c.name);
    let sec = if q.choice("secondary") == super::SECONDARY[1] {
        Sec::Wall
    } else {
        let arr = match q.choice("arrangement").as_str() {
            "Counter flow" => Arr::Counter,
            "Parallel flow" => Arr::Parallel,
            _ => Arr::Cross,
        };
        let flow = q.num("flow").map_err(&e)?;
        let cp = q.num("cp").map_err(&e)?;
        if flow < 0.0 {
            return Err(e("secondary mass flow cannot be negative".into()));
        }
        if cp <= 0.0 {
            return Err(e("secondary specific heat must be positive".into()));
        }
        Sec::Stream { c: flow * cp, arr }
    };
    let ext = match thermal.as_mut() {
        Some(th) => th.ext_attach(c.id, "heat").map_err(&e)?,
        None => None,
    };
    let t_in_fn = q.func("T_in");
    let gp = RefHxGeomParams::try_read(q).map_err(&e)?;
    let geo = if gp.geometry == super::GEOMETRY[1] {
        Some(Geom {
            circuits: gp.circuits.max(1) as f64,
            len: gp.tube_len.max(1e-3),
            d: gp.tube_id.max(0.1) * 1e-3,
            bend_k: gp.bend_k.max(0.0),
            bends: gp.bends.max(0.0),
            rough: gp.rough.max(0.0) * 1e-6,
            header_vol: gp.header_vol.max(0.0) * 1e-3,
        })
    } else {
        None
    };
    Ok(Hx {
        comp: c.name.clone(),
        evap,
        ua: q.num("ua").map_err(&e)?.max(0.0),
        ua1: q.num("ua1").map_err(&e)?.clamp(0.0, 10.0),
        nseg: (q.int("nseg").map_err(&e)?.clamp(2, 400)) as usize,
        vol: match &geo {
            Some(g) => g.volume(),
            None => q.num("vol").map_err(&e)?.max(0.0) * 1e-3,
        },
        sec,
        fan: q.func("fan"),
        t_sec: t_in_fn.eval(0.0),
        t_in_fn,
        ext,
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
        geo,
    })
}

/// What the thermal network took from each node since the last settlement, against what the refrigerant
/// received (see [`Settle`]). Guarded on `dt_th > 0` so intermediate refrigerant substeps never re-settle
/// against stale thermal heat.
pub(super) fn settle_debts(
    thermal: Option<&crate::thermal_net::Runtime>,
    dt: Option<f64>,
    hxs: &[Hx],
    settle: &mut [Settle],
) {
    let (Some(th), Some(_)) = (thermal, dt) else { return };
    for (hx, st) in hxs.iter().zip(settle.iter_mut()) {
        if let Some(i) = hx.ext {
            let (e_cum, t_cum, dt_last_macro) = th.ext_energy(i);
            let dt_th = t_cum - st.th_t_prev;
            if st.dt > 0.0 && dt_th > 1e-15 {
                if (dt_th - st.dt).abs() <= 1e-9 * st.dt && (dt_th - dt_last_macro).abs() <= 1e-9 * st.dt {
                    st.debt += (st.q - th.ext_heat(i)) * st.dt;
                } else {
                    st.debt += st.q * st.dt - (e_cum - st.th_e_prev);
                }
                st.dt = 0.0;
                st.th_e_prev = e_cum;
                st.th_t_prev = t_cum;
            } else if st.dt == 0.0 {
                st.th_e_prev = e_cum;
                st.th_t_prev = t_cum;
            }
        }
    }
}

/// Heat flows of the heat exchangers to the thermal nodes: heat leaving a node = g·(T − t_f) + q, exact at the
/// current T. `exchanging`: the loop exchanges heat (it runs, or is dynamic).
pub(super) fn publish_heat(
    th: &mut crate::thermal_net::Runtime,
    hxs: &[Hx],
    settle: &mut [Settle],
    exchanging: bool,
    dt: Option<f64>,
    publish: bool,
) {
    for (hx, st) in hxs.iter().zip(settle.iter_mut()) {
        if let Some(i) = hx.ext {
            // the node is the air: it gives up the sensible part, the latent part comes with its moisture
            let qs = hx.q - hx.q_lat;
            let qr = if exchanging { qs } else { 0.0 };
            let g_eff = if exchanging && hx.g > 1e-12 { hx.g } else { 0.0 };
            if let Some(h) = dt {
                if publish && st.acc_dt == 0.0 {
                    // Single-step fast path (Fixed mode): bit-identical to single-rate settlement.
                    let extra = if h > 0.0 { st.debt / h } else { 0.0 };
                    if g_eff > 0.0 {
                        th.ext_set(i, g_eff, hx.t_sec - qs / g_eff, extra);
                    } else {
                        th.ext_set(i, 0.0, hx.t_sec, qr + extra);
                    }
                    (st.q, st.dt) = (qr, h);
                } else {
                    st.acc_e += qr * h;
                    st.acc_g += g_eff * h;
                    st.acc_gtsec += g_eff * hx.t_sec * h;
                    st.acc_dt += h;
                    if publish && st.acc_dt > 0.0 {
                        let dt_tot = st.acc_dt;
                        let g_bar = st.acc_g / dt_tot;
                        let qr_bar = st.acc_e / dt_tot;
                        let extra = st.debt / dt_tot;
                        if g_bar > 1e-12 {
                            let t_sec_bar = st.acc_gtsec / st.acc_g;
                            th.ext_set(i, g_bar, t_sec_bar - qr_bar / g_bar, extra);
                        } else {
                            th.ext_set(i, 0.0, hx.t_sec, qr_bar + extra);
                        }
                        (st.q, st.dt) = (qr_bar, dt_tot);
                        st.acc_e = 0.0;
                        st.acc_g = 0.0;
                        st.acc_gtsec = 0.0;
                        st.acc_dt = 0.0;
                    }
                }
            } else {
                if g_eff > 0.0 {
                    th.ext_set(i, g_eff, hx.t_sec - qs / g_eff, 0.0);
                } else {
                    th.ext_set(i, 0.0, hx.t_sec, qr);
                }
                (st.q, st.dt) = (qr, 0.0);
            }
        }
    }
}

fn cx_speed(sim: &mut crate::chrono::Sim, shaft: Option<(i32, i32)>) -> f64 {
    shaft.map(|(sid, _)| sim.shaft_get(sid)[1].abs() * 30.0 / PI).unwrap_or(0.0)
}

impl LoopRt {
    /// Speed command [rpm] at time t (thermostat state updated by the caller).
    fn command(&self, shaft_rpm: f64, t: f64, steady: bool) -> f64 {
        match self.drive {
            Drive::Speed => self.rpm.eval(t).max(0.0),
            Drive::Thermostat => {
                if steady || self.on {
                    self.rpm_on.max(0.0)
                } else {
                    0.0
                }
            }
            Drive::Shaft => {
                if steady {
                    self.rpm_static.max(0.0)
                } else {
                    shaft_rpm
                }
            }
        }
    }

    /// Secondary temperatures, fan speeds and valve setpoint at time t.
    fn inputs(&mut self, thermal: Option<&crate::thermal_net::Runtime>, t: f64) {
        for hx in self.lp.hxs.iter_mut() {
            hx.t_sec = match (hx.ext, thermal) {
                (Some(i), Some(th)) => th.ext_temp(i),
                _ => hx.t_in_fn.eval(t),
            };
            hx.fan_now = hx.fan.eval(t).max(0.0);
        }
        if let (Some(f), VMode::HighP(_)) = (&self.p_set, &self.lp.valve.mode) {
            self.lp.valve.p_set = f.eval(t).max(1.0);
        }
        if let Some(f) = &self.sh_fn
            && matches!(self.lp.valve.mode, VMode::Txv(_))
        {
            self.lp.valve.mode = VMode::Txv(f.eval(t).max(0.0));
        }
        for c in self.coils.iter_mut() {
            c.pre(&mut self.lp.hxs[c.hx], t);
        }
    }

    /// Speed [rpm] of the design cycle of the dynamic model.
    fn design_speed(&self, running: bool, t_end: f64) -> f64 {
        let n = match self.drive {
            Drive::Thermostat => self.rpm_on,
            Drive::Shaft => self.rpm_static,
            Drive::Speed => {
                let n0 = self.rpm.eval(0.0);
                if running && n0 > 1.0 {
                    n0
                } else {
                    (0..=400).map(|i| self.rpm.eval(t_end * i as f64 / 400.0)).fold(0.0, f64::max)
                }
            }
        };
        if n > 1.0 { n } else { 3000.0 }
    }

    /// p–h path of the running cycle in flow order (closed at the suction state).
    fn make_diagram(&mut self) {
        if let Some(d) = &self.dynamic {
            self.diagram = d.diagram(&self.lp);
            return;
        }
        let lp = &self.lp;
        let mut d: Vec<(f64, f64)> = lp.comp_path.clone();
        let mdot = lp.comp.mdot.max(1e-12);
        let f = &lp.fluid;
        let mut h = d.last().map(|x| x.1).unwrap_or(0.0);
        let mut p = lp.p_high;
        for e in &lp.seq {
            match *e {
                Elem::Hx(i) => {
                    d.extend(lp.hxs[i].path.iter().skip(1).copied());
                    h = lp.hxs[i].h_out;
                }
                Elem::Valve => {
                    p = lp.p_low;
                    d.push((p, h));
                }
                Elem::Receiver(_) => {
                    h = f.sat(p).hl;
                    d.push((p, h));
                }
                Elem::Accum(_) => {
                    h = f.sat(p).hv;
                    d.push((p, h));
                }
                Elem::IhxHot(k) => {
                    h -= lp.ihx[k].q / mdot;
                    d.push((p, h));
                }
                Elem::IhxCold(k) => {
                    h += lp.ihx[k].q / mdot;
                    d.push((p, h));
                }
            }
        }
        if let Some(first) = lp.comp_path.first() {
            d.push(*first);
        }
        self.diagram = d;
    }
}

/// p–h and T–s curves of one running cycle `diagram` (p, h) of the fluid `f`, with the saturation dome.
fn cycle_curves(res: &mut CaseResult, c: String, f: &fluid::Fluid, diagram: &[(f64, f64)]) {
    let dome = f.dome(60);
    let mut dh: Vec<f64> = dome.iter().map(|d| d.0 / 1e3).collect();
    let mut dp: Vec<f64> = dome.iter().map(|d| d.5).collect();
    dh.extend(dome.iter().rev().skip(1).map(|d| d.1 / 1e3));
    dp.extend(dome.iter().rev().skip(1).map(|d| d.5));
    let mut ds: Vec<f64> = dome.iter().map(|d| d.2 / 1e3).collect();
    // liquid side at the bubble point, vapor side at the dew point (equal for pure fluids)
    let mut dt: Vec<f64> = dome.iter().map(|d| d.6).collect();
    ds.extend(dome.iter().rev().skip(1).map(|d| d.3 / 1e3));
    dt.extend(dome.iter().rev().skip(1).map(|d| d.4));
    let states: Vec<_> = diagram.iter().map(|(p, h)| f.state(*p, *h)).collect();
    let mut push = |name: &str, xn: &str, xu: &str, u: &str, x: Vec<f64>, y: Vec<f64>, log_y: bool| {
        res.curves.push(Curve {
            comp: c.clone(),
            name: name.into(),
            x_name: xn.into(),
            x_unit: xu.into(),
            unit: u.into(),
            x,
            y,
            log_x: false,
            log_y,
            domain: CurveDomain::Refrig,
        });
    };
    push(
        "p–h cycle",
        "specific enthalpy",
        "kJ/kg",
        "Pa",
        diagram.iter().map(|d| d.1 / 1e3).collect(),
        diagram.iter().map(|d| d.0).collect(),
        true,
    );
    push("p–h saturation dome", "specific enthalpy", "kJ/kg", "Pa", dh, dp, true);
    push(
        "T–s cycle",
        "specific entropy",
        "kJ/(kg·K)",
        "K",
        states.iter().map(|s| s.s / 1e3).collect(),
        states.iter().map(|s| s.t).collect(),
        false,
    );
    push("T–s saturation dome", "specific entropy", "kJ/(kg·K)", "K", ds, dt, false);
}

impl RefRt {
    /// Sets the speed command [rpm] of the compressor `comp` (control blocks; 'Speed over time' drive, the
    /// start-up lag 'tau' still applies). False when it is not a compressor of the model or not speed driven.
    pub fn set_speed(&mut self, comp: &str, rpm: f64) -> bool {
        if self.live_locked.contains(&(comp.to_string(), "rpm".to_string())) {
            return true;
        }
        let mut ok = false;
        for l in self.loops.iter_mut().filter(|l| l.lp.comp.comp == comp && l.drive == Drive::Speed) {
            l.rpm = FnSpec::Const { v: rpm.max(0.0) };
            ok = true;
        }
        for p in self.power.iter_mut() {
            ok |= p.set_speed(comp, rpm);
        }
        ok
    }

    /// Sets the opening [fraction of the design flow area, 0 to 5] of the expansion valve `comp` (control blocks): the
    /// valve then follows this command instead of its own superheat / pressure controller, with its actuator lag.
    /// False when it is not a controlled valve of a dynamic loop of the model.
    pub fn set_opening(&mut self, comp: &str, opening: f64) -> bool {
        if self.live_locked.contains(&(comp.to_string(), "opening".to_string())) {
            return true;
        }
        let mut ok = false;
        for l in
            self.loops.iter_mut().filter(|l| l.lp.valve.comp == comp && !matches!(l.lp.valve.mode, VMode::Orifice(_)))
        {
            if let Some(d) = l.dynamic.as_mut() {
                d.ext = Some(opening.clamp(0.0, 5.0));
                ok = true;
            }
        }
        ok
    }

    /// Whether a refrigerant component has a live-controllable input `key`.
    pub(crate) fn has_live_input(&self, comp: &str, key: &str) -> bool {
        match key {
            "rpm" => {
                self.loops.iter().any(|l| l.lp.comp.comp == comp && l.drive == Drive::Speed)
                    || self.power.iter().any(|p| p.has_speed_input(comp))
            }
            "opening" => self.loops.iter().any(|l| {
                l.lp.valve.comp == comp && !matches!(l.lp.valve.mode, VMode::Orifice(_)) && l.dynamic.is_some()
            }),
            "fan" => self.loops.iter().any(|l| l.lp.hxs.iter().any(|h| h.comp == comp)),
            _ => false,
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a refrigerant loop element.
    pub fn set_live(&mut self, comp: &str, key: &str, val: Option<f64>) {
        let lk = (comp.to_string(), key.to_string());
        match key {
            "rpm" => {
                for l in self.loops.iter_mut().filter(|l| l.lp.comp.comp == comp && l.drive == Drive::Speed) {
                    match val {
                        Some(v) => {
                            self.saved_fn.entry(lk.clone()).or_insert_with(|| l.rpm.clone());
                            l.rpm = FnSpec::Const { v: v.max(0.0) };
                            self.live_locked.insert(lk.clone());
                        }
                        None => {
                            self.live_locked.remove(&lk);
                            if let Some(orig) = self.saved_fn.remove(&lk) {
                                l.rpm = orig;
                            }
                        }
                    }
                }
            }
            "opening" => {
                for l in self
                    .loops
                    .iter_mut()
                    .filter(|l| l.lp.valve.comp == comp && !matches!(l.lp.valve.mode, VMode::Orifice(_)))
                {
                    if let Some(d) = l.dynamic.as_mut() {
                        match val {
                            Some(v) => {
                                d.ext = Some(v.clamp(0.0, 5.0));
                                self.live_locked.insert(lk.clone());
                            }
                            None => {
                                self.live_locked.remove(&lk);
                                d.ext = None;
                            }
                        }
                    }
                }
            }
            "fan" => {
                for l in self.loops.iter_mut() {
                    for hx in l.lp.hxs.iter_mut().filter(|h| h.comp == comp) {
                        match val {
                            Some(v) => {
                                self.saved_fn.entry(lk.clone()).or_insert_with(|| hx.fan.clone());
                                hx.fan = FnSpec::Const { v: v.clamp(0.0, 1.0) };
                                self.live_locked.insert(lk.clone());
                            }
                            None => {
                                self.live_locked.remove(&lk);
                                if let Some(orig) = self.saved_fn.remove(&lk) {
                                    hx.fan = orig;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Inputs at time `t` (secondary temperatures, speeds, setpoints), cycle solve or dynamic step,
    /// coupling to the thermal network and the shafts. `dt`: the step (None: initial state or a Static
    /// iteration). When `publish` is false (intermediate multi-rate substep before thermal runs), heat
    /// exchanges are accumulated in time and published once on the final substep (`publish == true`).
    fn update(
        &mut self,
        sim: &mut crate::chrono::Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        t: f64,
        dt: Option<f64>,
        steady: bool,
        publish: bool,
    ) -> Result<(), String> {
        for l in self.loops.iter_mut() {
            // What the thermal network took from each node since the last settlement, against what the
            // refrigerant received. Guarded on `dt_th > 0` so intermediate refrigerant substeps never
            // re-settle against stale thermal heat.
            settle_debts(thermal.as_deref(), dt, &l.lp.hxs, &mut l.settle);
            l.inputs(thermal.as_deref(), t);
            if let (Some(i), Some(th), Drive::Thermostat, false) = (l.sensor, thermal.as_deref(), l.drive, steady) {
                let ts = th.ext_temp(i);
                if l.on && ts < l.t_cut_out {
                    l.on = false;
                } else if !l.on && ts > l.t_cut_in {
                    l.on = true;
                }
            }
            let shaft_rpm = cx_speed(sim, l.shaft);
            let held = l.coils.iter().any(|c| c.holds_compressor());
            let cmd = if held { 0.0 } else { l.command(shaft_rpm, t, steady) };
            l.n_eff = match dt {
                // start-up lag on acceleration only: a stop is immediate
                Some(h) if l.tau > 0.0 && l.drive != Drive::Shaft && cmd > l.n_eff && cmd > 0.0 => {
                    l.n_eff + (cmd - l.n_eff) * (1.0 - (-h / l.tau).exp())
                }
                _ => cmd,
            };
            l.lp.comp.n = l.n_eff;
            let live = l.dynamic.is_some();
            // quasi-steady: a shaft-driven compressor spinning up between SPIN_LO and SPIN_HI pumps with a smooth ramp
            let ramp = if l.drive == Drive::Shaft && !live {
                smoothstep((l.n_eff - SPIN_LO) / (SPIN_HI - SPIN_LO))
            } else {
                f64::from(l.n_eff > 1.0)
            };
            let mut run = ramp > 0.0;
            if let Some(d) = l.dynamic.as_mut() {
                match dt {
                    Some(h) => d.advance(&mut l.lp, h)?,
                    None => d.publish(&mut l.lp),
                }
                if run {
                    l.make_diagram();
                }
            } else if run {
                if !steady && let Some(reason) = l.lp.out_of_envelope() {
                    self.n_warn += 1;
                    if self.warnings.len() < 5 {
                        self.warnings
                            .push(format!("{}: compressor tripped at t = {t:.3} s ({reason})", l.lp.comp.comp));
                    }
                    l.lp.idle();
                    l.lp.started = false;
                    run = false;
                } else {
                    // below SPIN_HI the cycle is solved at SPIN_HI and scaled
                    l.lp.comp.n = if ramp < 1.0 { SPIN_HI } else { l.n_eff };
                    let (r, cache_hit) = l.lp.solve_cached(&mut l.cycle_cache);
                    if !cache_hit {
                        self.solves += 1;
                    }
                    let bad_solve = r > 5e-3;
                    // In transient quasi-steady operation, never publish an unconverged iterate that violates
                    // the First Law (h_end != h_suc) or a cycle whose pressure ratio collapsed to no lift
                    // (p_high -> p_low, where shaft work vanishes and COP diverges): trip the compressor off
                    // for this step so energy balances close identically across the thermal coupling.
                    let no_lift = !steady && l.lp.p_high < 1.01 * l.lp.p_low;
                    let trip = !steady
                        && (no_lift
                            || (bad_solve && (l.lp.energy_imbalance() > 0.02 || l.lp.p_high < 1.05 * l.lp.p_low)));
                    if bad_solve || no_lift {
                        self.n_warn += 1;
                        if self.warnings.len() < 5 {
                            if bad_solve {
                                self.warnings.push(format!(
                                    "{}: the cycle did not converge at t = {t:.3} s (residual {r:.2e}, {} iterations{}{})",
                                    l.lp.comp.comp,
                                    l.lp.iterations,
                                    l.lp.hint(),
                                    if trip { "; compressor tripped off for this step" } else { "" }
                                ));
                            } else {
                                self.warnings.push(format!(
                                    "{}: the high pressure ({:.2} bar) collapsed to the low pressure ({:.2} bar, no compression lift) at t = {t:.3} s; compressor tripped off for this step",
                                    l.lp.comp.comp,
                                    l.lp.p_high / 1e5,
                                    l.lp.p_low / 1e5
                                ));
                            }
                        }
                    }
                    if trip {
                        l.lp.idle();
                        l.lp.started = false;
                        run = false;
                    } else {
                        if ramp < 1.0 {
                            l.lp.comp.mdot *= ramp;
                            l.lp.comp.p_shaft *= ramp;
                            for hx in l.lp.hxs.iter_mut() {
                                // the conductance dQ/dT_sec scales with the duty: the linearization q + g·(T − T_sec) stays consistent
                                hx.q *= ramp;
                                hx.q_lat *= ramp;
                                hx.g *= ramp;
                            }
                            for ix in l.lp.ihx.iter_mut() {
                                ix.q *= ramp;
                            }
                            l.lp.comp.n = l.n_eff;
                        }
                        let w = (l.lp.comp.n * 2.0 * PI / 60.0).max(1e-9);
                        l.lp.comp.torque = l.lp.comp.p_shaft / w;
                        l.make_diagram();
                    }
                }
            } else {
                l.lp.idle();
            }
            if let Some(ev) = &l.lp.valve.eev
                && run
                && !live
                && l.lp.valve.cda > ev.cda_max * 1.001
                && self.warnings.len() < 5
            {
                self.warnings.push(format!("{}: the cycle needs C_d·A = {:.3} mm² at t = {t:.3} s, more than the electronic valve passes fully open ({:.3} mm²): its superheat control saturates", l.lp.valve.comp, l.lp.valve.cda * 1e6, ev.cda_max * 1e6));
            }
            for c in l.coils.iter_mut() {
                c.post(&l.lp.hxs[c.hx], dt.unwrap_or(0.0), run || live);
            }
            // heat flows to the thermal nodes: heat leaving a node = g·(T − t_f) + q, exact at the current T
            if let Some(th) = thermal.as_deref_mut() {
                publish_heat(th, &l.lp.hxs, &mut l.settle, run || live, dt, publish);
            }
            if let Some((sid, item)) = l.shaft {
                // load torque against the rotation, whichever way the shaft turns
                let sgn = if sim.shaft_get(sid)[1] < 0.0 { -1.0 } else { 1.0 };
                sim.shaft_torque_set(item, if run && !steady { -sgn * l.lp.comp.torque } else { 0.0 });
            }
            if let Some(h) = dt {
                let (qc, qh, pin) = l.duties();
                if qc.is_finite() {
                    l.e_cool += qc * h;
                }
                if qh.is_finite() {
                    l.e_heat += qh * h;
                }
                if pin.is_finite() && pin > 0.0 {
                    l.e_in += pin * h;
                }
                l.t_total += h;
                if run {
                    l.t_on += h;
                }
            }
        }
        for pr in self.power.iter_mut() {
            pr.update(
                sim,
                thermal.as_deref_mut(),
                t,
                dt,
                steady,
                publish,
                &mut self.warnings,
                &mut self.n_warn,
                &mut self.solves,
            )?;
        }
        Ok(())
    }

    /// One study step from `t0` (before the thermal network and Chrono advance).
    pub fn step(
        &mut self,
        sim: &mut crate::chrono::Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        self.step_publish(sim, thermal, t0, dt, true)
    }

    /// Advances the refrigerant loops over a substep `dt` from `t0`, publishing accumulated thermal
    /// exchanges and debt settlement to the thermal network only when `publish` is true.
    pub fn step_publish(
        &mut self,
        sim: &mut crate::chrono::Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
        publish: bool,
    ) -> Result<(), String> {
        self.update(sim, thermal, t0 + dt, Some(dt), false, publish)?;
        self.outputs();
        Ok(())
    }

    /// Static study: the steady running state of every loop together with the steady state of the
    /// thermal network (fixed-point iteration).
    pub fn steady(
        &mut self,
        sim: &mut crate::chrono::Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
    ) -> Result<(), String> {
        let mut last: Vec<f64> = vec![];
        let (mut converged, mut dev) = (true, 0.0);
        for _ in 0..200 {
            self.update(sim, thermal.as_deref_mut(), 0.0, None, true, true)?;
            let Some(th) = thermal.as_deref_mut() else { break };
            th.steady()?;
            let now: Vec<f64> = self
                .loops
                .iter()
                .flat_map(|l| l.lp.hxs.iter())
                .chain(self.power.iter().flat_map(|p| p.pl.hxs.iter()))
                .filter_map(|h| h.ext.map(|i| th.ext_temp(i)))
                .collect();
            if now.is_empty() {
                converged = true;
                break;
            }
            dev = now
                .iter()
                .zip(&last)
                .map(|(a, b)| (a - b).abs())
                .fold(if last.is_empty() { f64::INFINITY } else { 0.0 }, f64::max);
            last = now;
            converged = dev < 1e-5;
            if converged {
                break;
            }
        }
        if !converged {
            self.n_warn += 1;
            self.warnings.push(format!("the refrigerant loops and the thermal network did not reach a steady state within 200 iterations (largest change of a heat exchanger temperature {dev:.2e} K); the Static result is not converged"));
        }
        self.update(sim, thermal, 0.0, None, true, true)?;
        self.outputs();
        for l in &self.loops {
            if l.lp.running() && l.lp.residual > 1e-3 {
                return Err(format!(
                    "{}: the refrigerant cycle did not converge (residual {:.2e}{}); check the heat exchanger sizes, the secondary temperatures and the closures",
                    l.lp.comp.comp,
                    l.lp.residual,
                    l.lp.hint()
                ));
            }
        }
        for p in &self.power {
            if p.pl.running() && p.pl.residual > 1e-3 {
                return Err(format!(
                    "{}: the power cycle did not converge (residual {:.2e}{}); check the heat exchanger sizes, the secondary temperatures, the pump speed against the design flow of the turbine, and the closure",
                    p.pl.pump.comp,
                    p.pl.residual,
                    p.pl.hint()
                ));
            }
        }
        Ok(())
    }

    fn labels(&self) -> Vec<(String, String, String)> {
        let mut v = vec![];
        let lab = |v: &mut Vec<(String, String, String)>, c: &str, n: &str, u: &str| {
            v.push((c.to_string(), n.to_string(), u.to_string()))
        };
        for l in &self.loops {
            let c = &l.lp.comp.comp;
            // a shaft-driven compressor knows no electrical input: its COP is per shaft power
            let p_in = if l.drive == Drive::Shaft { "power input (shaft)" } else { "electrical power" };
            let t_cond = if matches!(l.lp.valve.mode, VMode::HighP(_)) {
                "condensing temperature (T_c when transcritical)"
            } else {
                "condensing temperature"
            };
            for (n, u) in [
                ("speed", "rpm"),
                ("running", "-"),
                ("mass flow", "kg/s"),
                ("shaft power", "W"),
                (p_in, "W"),
                ("torque", "N·m"),
                ("suction pressure", "Pa"),
                ("discharge pressure", "Pa"),
                ("pressure ratio", "-"),
                ("evaporating temperature", "K"),
                (t_cond, "K"),
                ("suction temperature", "K"),
                ("suction superheat", "K"),
                ("discharge temperature", "K"),
                ("volumetric efficiency", "-"),
                ("cooling capacity", "W"),
                ("heating capacity", "W"),
                ("COP cooling", "-"),
                ("COP heating", "-"),
                ("refrigerant in heat exchangers", "kg"),
                ("energy input", "J"),
            ] {
                lab(&mut v, c, n, u);
            }
            for hx in &l.lp.hxs {
                let c = &hx.comp;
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
                    lab(&mut v, c, n, u);
                }
            }
            let c = &l.lp.valve.comp;
            for (n, u) in [
                ("mass flow", "kg/s"),
                ("inlet temperature", "K"),
                ("inlet subcooling", "K"),
                ("outlet quality", "-"),
                ("flow area C_d·A", "mm²"),
                ("high-pressure setpoint", "Pa"),
            ] {
                if n == "high-pressure setpoint" && !matches!(l.lp.valve.mode, VMode::HighP(_)) {
                    continue;
                }
                lab(&mut v, c, n, u);
            }
            if l.lp.valve.eev.is_some() {
                lab(&mut v, c, "superheat setpoint", "K");
                lab(&mut v, c, "stroke fraction", "-");
            }
            if l.lp.fluid.glide {
                // blends with temperature glide: the bubble points next to the dew points of the pressures,
                // and the evaporator inlet temperature (below the evaporating dew point by up to the glide)
                lab(&mut v, &l.lp.comp.comp, "evaporating bubble temperature", "K");
                lab(&mut v, &l.lp.comp.comp, "condensing bubble temperature", "K");
                lab(&mut v, c, "outlet temperature", "K");
            }
            for (c, _) in l.lp.receivers.iter().chain(l.lp.accums.iter()) {
                lab(&mut v, c, "pressure", "Pa");
                lab(&mut v, c, "temperature", "K");
            }
            for ix in &l.lp.ihx {
                lab(&mut v, &ix.comp, "heat flow", "W");
            }
            if l.dynamic.is_some() {
                lab(&mut v, &l.lp.comp.comp, "refrigerant charge", "kg");
                for hx in &l.lp.hxs {
                    lab(&mut v, &hx.comp, "inlet pressure", "Pa");
                    lab(&mut v, &hx.comp, "outlet pressure", "Pa");
                    lab(&mut v, &hx.comp, "pressure drop", "Pa");
                }
                lab(&mut v, &l.lp.valve.comp, "pressure drop", "Pa");
                lab(&mut v, &l.lp.valve.comp, "opening", "-");
                for (c, _) in l.lp.receivers.iter().chain(l.lp.accums.iter()) {
                    lab(&mut v, c, "liquid level", "-");
                    lab(&mut v, c, "refrigerant mass", "kg");
                }
            }
            for coil in &l.coils {
                for (n, u) in CoilRt::labels() {
                    lab(&mut v, &coil.comp, n, u);
                }
            }
        }
        for p in &self.power {
            p.labels(&mut v);
        }
        v
    }

    fn outputs(&mut self) {
        let mut o = vec![];
        for l in &self.loops {
            let lp = &l.lp;
            let f = &lp.fluid;
            let c = &lp.comp;
            let live = l.dynamic.is_some();
            // running: the compressor pumps; live: states and heat flows exist (always when dynamic)
            let run = if live { c.n > 1.0 } else { c.mdot > 0.0 };
            let show = run || live;
            let (qc, qh, pin) = l.duties();
            let suc = c.suc.filter(|_| run);
            let dis = c.dis.filter(|_| run);
            let t_evap = f.tsat(lp.p_low);
            let t_cond = f.tsat(lp.p_high.min(f.pc));
            o.extend([
                c.n * f64::from(u8::from(run)),
                f64::from(u8::from(run)),
                c.mdot,
                c.p_shaft,
                if l.drive == Drive::Shaft { c.p_shaft } else { c.p_shaft / c.eta_motor },
                c.torque * f64::from(u8::from(run)),
                lp.p_low,
                lp.p_high,
                lp.p_high / lp.p_low.max(1.0),
                t_evap,
                t_cond,
                suc.map(|s| s.t).unwrap_or(t_evap),
                suc.map(|s| s.t - s.tsat).unwrap_or(0.0),
                dis.map(|s| s.t).unwrap_or(t_cond),
                c.eta_v_now,
                qc,
                qh,
                if pin > 1e-9 { (qc / pin).max(0.0) } else { 0.0 },
                if pin > 1e-9 { (qh / pin).max(0.0) } else { 0.0 },
                lp.charge,
                l.e_in,
            ]);
            for hx in &lp.hxs {
                let st = hx.out;
                let t_out = st.map(|s| s.t).unwrap_or(hx.t_sec);
                // with pressure drops every exchanger has its own saturation temperature (at its outlet)
                let tsat = match st {
                    Some(s) if live => s.tsat,
                    _ if hx.evap => t_evap,
                    _ => t_cond,
                };
                let margin = match st {
                    Some(s) if show => {
                        if hx.evap {
                            (s.t - s.tsat).max(0.0) * f64::from(u8::from(s.x >= 1.0))
                        } else {
                            // subcooling below the bubble point (the dew point for blends with glide)
                            (s.tsat_l - s.t).max(0.0) * f64::from(u8::from(s.x <= 0.0 && s.sub))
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
                    tsat,
                    hx.t_sec,
                    if show { hx.t_sec_out } else { hx.t_sec },
                    if show { hx.mass } else { 0.0 },
                ]);
            }
            let v = &lp.valve;
            let vin = v.inlet.filter(|_| show);
            o.extend([
                l.dynamic.as_ref().map(|d| d.valve_mdot).unwrap_or(c.mdot),
                vin.map(|s| s.t).unwrap_or(t_cond),
                vin.map(|s| if s.sub && s.x <= 0.0 { s.tsat_l - s.t } else { 0.0 }).unwrap_or(0.0),
                v.outlet.filter(|_| show).map(|s| s.quality()).unwrap_or(0.0),
                if show { v.cda * 1e6 } else { 0.0 },
            ]);
            if matches!(v.mode, VMode::HighP(_)) {
                o.push(v.p_set);
            }
            if let Some(ev) = &v.eev {
                o.push(if let VMode::Txv(sh) = v.mode { sh } else { 0.0 });
                o.push(match &l.dynamic {
                    Some(d) => d.opening,
                    None if show => ev.position_for(v.cda).unwrap_or(1.0),
                    None => 0.0,
                });
            }
            if f.glide {
                let t_evap_l = f.sat(lp.p_low).tl;
                o.push(t_evap_l);
                o.push(if lp.p_high < f.pc { f.sat(lp.p_high).tl } else { t_cond });
                o.push(v.outlet.filter(|_| show).map(|s| s.t).unwrap_or(t_evap_l));
            }
            for (_, st) in lp.receivers.iter() {
                o.push(st.filter(|_| live).map(|s| s.p).unwrap_or(lp.p_high));
                o.push(st.filter(|_| show).map(|s| s.t).unwrap_or(t_cond));
            }
            for (_, st) in lp.accums.iter() {
                o.push(st.filter(|_| live).map(|s| s.p).unwrap_or(lp.p_low));
                o.push(st.filter(|_| show).map(|s| s.t).unwrap_or(t_evap));
            }
            for ix in &lp.ihx {
                o.push(if show { ix.q } else { 0.0 });
            }
            if let Some(d) = &l.dynamic {
                o.push(d.charge);
                for j in 0..lp.hxs.len() {
                    let (a, b) = d.hx_pressures(lp, j);
                    o.extend([a, b, a - b]);
                }
                o.extend([d.valve_dp(lp), d.opening]);
                for k in 0..lp.receivers.len() {
                    let (level, m) = d.vessel(lp, false, k);
                    o.extend([level, m]);
                }
                for k in 0..lp.accums.len() {
                    let (level, m) = d.vessel(lp, true, k);
                    o.extend([level, m]);
                }
            }
            for coil in &l.coils {
                o.extend(coil.outputs());
            }
        }
        for p in &self.power {
            p.outputs(&mut o);
        }
        for v in o.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        self.out = o;
    }

    /// Run metrics: mean COP, energies, duty cycle (Transient), or the operating point (Static).
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let safe_cop = |num: f64, den: f64| -> f64 {
            if num.is_finite() && den.is_finite() && den > 1e-9 && num > 0.0 {
                let v = num / den;
                if v.is_finite() { v } else { 0.0 }
            } else {
                0.0
            }
        };
        for l in &self.loops {
            let c = l.lp.comp.comp.clone();
            let mut m = |n: &str, v: f64, u: &str| {
                out.push((c.clone(), n.to_string(), if v.is_finite() { v } else { 0.0 }, u.to_string()))
            };
            if l.t_total > 0.0 {
                m("mean COP cooling", safe_cop(l.e_cool, l.e_in), "-");
                m("mean COP heating", safe_cop(l.e_heat, l.e_in), "-");
                m("cooling energy", l.e_cool / 3.6e6, "kWh");
                m("heating energy", l.e_heat / 3.6e6, "kWh");
                m("energy input", l.e_in / 3.6e6, "kWh");
                m("duty cycle", 100.0 * l.t_on / l.t_total, "%");
            } else {
                let (qc, qh, pin) = l.duties();
                m("cooling capacity", qc, "W");
                m("heating capacity", qh, "W");
                m("power input", pin, "W");
                m("COP cooling", safe_cop(qc, pin), "-");
                m("COP heating", safe_cop(qh, pin), "-");
                m("suction pressure", l.lp.p_low / 1e5, "bar");
                m("discharge pressure", l.lp.p_high / 1e5, "bar");
            }
        }
        for p in &self.power {
            p.metrics(out);
        }
    }

    /// p–h and T–s diagrams of the last running state of every loop, with the saturation dome.
    pub fn curves(&self, res: &mut CaseResult) {
        for l in &self.loops {
            if l.diagram.len() < 2 {
                continue;
            }
            cycle_curves(res, format!("{} ({})", l.lp.comp.comp, l.lp.fluid.name), &l.lp.fluid, &l.diagram);
        }
        for p in &self.power {
            if p.diagram().len() >= 2 {
                cycle_curves(res, format!("{} ({})", p.pl.pump.comp, p.pl.fluid.name), &p.pl.fluid, p.diagram());
            }
        }
    }

    pub fn summary(&self) -> String {
        let mut s = format!("refrigerant cycles: {} loop(s), {} cycle solve(s)", self.loops.len(), self.solves);
        for l in &self.loops {
            if let Some(d) = &l.dynamic {
                s += &format!(
                    "\n  {}: dynamic loop, {} internal time steps, charge {:.5} kg",
                    l.lp.comp.comp, d.substeps, d.charge
                );
            }
        }
        for l in &self.loops {
            let lp = &l.lp;
            let (qc, qh, pin) = l.duties();
            s += &format!(
                "\n  {} ({}): p_low {:.3} bar, p_high {:.3} bar, ṁ {:.4} kg/s, cooling {:.0} W, heating {:.0} W, input {:.0} W{}",
                lp.comp.comp,
                lp.fluid.name,
                lp.p_low / 1e5,
                lp.p_high / 1e5,
                lp.comp.mdot,
                qc,
                qh,
                pin,
                if pin.is_finite() && pin > 1e-9 && qc.is_finite() && qh.is_finite() {
                    format!(", COP {:.2} (heating {:.2})", (qc / pin).max(0.0), (qh / pin).max(0.0))
                } else {
                    String::new()
                }
            );
        }
        for p in &self.power {
            s += &p.summary();
        }
        for l in &self.loops {
            if l.dynamic.as_ref().is_some_and(|d| d.floored) {
                s += &format!(
                    "\n  warning: {}: the suction pressure came down to {:.2} bar, the lowest of the property table; the compressor flow was reduced there (check the expansion valve, charge and evaporator size)",
                    l.lp.comp.comp,
                    l.lp.fluid.p_min / 1e5
                );
            }
        }
        for w in &self.warnings {
            s += &format!("\n  warning: {w}");
        }
        if self.n_warn > self.warnings.len() {
            s += &format!("\n  … {} unconverged cycle solves in total", self.n_warn);
        }
        s
    }
}

impl LoopRt {
    /// Cooling duty (evaporators and the IHX excluded), heating duty (condensers / gas coolers) and the
    /// power input (electrical, or shaft power for a shaft-driven compressor) [W].
    fn duties(&self) -> (f64, f64, f64) {
        // the dynamic loop exchanges heat (migration, warm-up) while its compressor stands
        if self.dynamic.is_none() && self.lp.comp.mdot <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let qc: f64 = self.lp.hxs.iter().filter(|h| h.evap).map(|h| if h.q.is_finite() { h.q } else { 0.0 }).sum();
        let qh: f64 = self.lp.hxs.iter().filter(|h| !h.evap).map(|h| if h.q.is_finite() { -h.q } else { 0.0 }).sum();
        let p_sh = if self.lp.comp.p_shaft.is_finite() { self.lp.comp.p_shaft } else { 0.0 };
        let pin = if self.drive == Drive::Shaft { p_sh } else { p_sh / self.lp.comp.eta_motor };
        (qc, qh, pin)
    }
}

impl crate::assemble::Built {
    /// Advances the refrigerant loops over a study step (after the CFD domains, before the thermal network and Chrono).
    pub(crate) fn refrig_step_publish(&mut self, t0: f64, dt: f64, publish: bool) -> Result<(), String> {
        if let Some(mut r) = self.domains.take_typed::<RefRt>() {
            let res = r.step_publish(
                &mut self.sim,
                self.domains.get_mut_typed::<crate::thermal_net::Runtime>(),
                t0,
                dt,
                publish,
            );
            self.domains.put_typed(r);
            res?;
        }
        Ok(())
    }
}

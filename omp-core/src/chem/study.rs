//! The chemistry studies: parsing of the attributes (shared by the model check and the run) and the sweeps.

use super::reactor::{Reactor, ReactorKind, heat_wired};
use super::*;
use crate::exec::STOPPED;
use crate::gas::cantera::{self, Gas};
use crate::gas::thermo::{self, Mech};
use crate::issue::Issue;
use crate::model::Component;
use crate::params::P;
use crate::result::{Curve, CurveDomain};
use crate::run::CaseResult;
use crate::validate::analysis_map;
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const NEEDS_CANTERA: &str = "needs Cantera (run scripts/build_cantera.sh and rebuild)";

fn chem_worker_count(n_items: usize) -> usize {
    if n_items <= 1 {
        return 1;
    }
    crate::exec::performance_cores().min(crate::exec::thread_budget()).min(n_items).max(1)
}

// ---- mixture ------------------------------------------------------------------------------------------------------

pub(super) struct Mixture {
    pub(super) file: String,
    pub(super) phase: String,
    pub(super) mech: Arc<Mech>,
    comp: String,
    fuel: String,
    oxidizer: String,
    x: String,
    pub(super) phi: f64,
    /// K
    pub(super) t: f64,
    /// Pa
    pub(super) p: f64,
}

fn has(p: &P, key: &str) -> bool {
    crate::library::def(&p.comp.kind).and_then(|d| d.param(key)).is_some()
}

pub(super) fn mixture(p: &P) -> Result<Mixture, String> {
    let name = &p.comp.name;
    let gas_setup_comp = p.project.components.iter().find(|c| c.kind == "gas_setup");
    let m = if !analysis_map::has_non_default_param(p.comp, "mech")
        && let Some(gs) = gas_setup_comp
        && analysis_map::has_non_default_param(gs, "mech")
    {
        analysis_map::eval_comp_choice(p.project, p.case, gs, "mech")
    } else {
        p.choice("mech")
    };
    let (file, phase) = if m == MECHS[MECHS.len() - 1] {
        let local_file = p.text("file");
        let f = if !analysis_map::is_param_driven(p.comp, "file")
            && local_file.trim().is_empty()
            && let Some(gs) = gas_setup_comp
        {
            P { comp: gs, project: p.project, case: p.case }.text("file")
        } else {
            local_file
        };
        if f.trim().is_empty() {
            return Err(format!("{name}: choose a mechanism file"));
        }
        let local_phase = p.text("phase");
        let ph = if !analysis_map::is_param_driven(p.comp, "phase")
            && local_phase.trim().is_empty()
            && let Some(gs) = gas_setup_comp
        {
            P { comp: gs, project: p.project, case: p.case }.text("phase")
        } else {
            local_phase
        };
        (f, ph)
    } else {
        let f = m.split_whitespace().next().unwrap_or("gri30.yaml").to_string();
        let ph = preset_phase(&f).to_string();
        (f, ph)
    };
    let mech = thermo::load(&file, &phase).map_err(|e| format!("{name}: {e}"))?;
    let mut t = if has(p, "T0") { p.num("T0")? } else { 300.0 };
    let mut pr = p.num("p0")?;
    let wired_gas = analysis_map::connected_by_kinds(
        p.project,
        p.comp.id,
        &["gas"],
        &["gas_ambient", "gas_volume", "gas_combustor", "gas_source"],
    );
    // A gas component wired to the 'gas' interface always supplies the initial temperature and
    // pressure (taking precedence over default or hardcoded T0 / p0 attributes, unless driven by a
    // parametric case sweep); an unwired Gas Setup supplies a fallback when T0 / p0 is still at
    // its library default and Gas Setup carries a non-default T_amb / p_amb.
    if has(p, "T0") && !analysis_map::is_param_driven(p.comp, "T0") {
        let t_wired = wired_gas.iter().find_map(|c| analysis_map::eval_comp_temp(p.project, p.case, c));
        if let Some(tg) = t_wired {
            t = tg;
        } else if !analysis_map::has_non_default_param(p.comp, "T0")
            && let Some(gs) = gas_setup_comp
            && analysis_map::has_non_default_param(gs, "T_amb")
            && let Some(tg) = analysis_map::eval_comp_temp(p.project, p.case, gs)
        {
            t = tg;
        }
    }
    if !analysis_map::is_param_driven(p.comp, "p0") {
        let p_wired = wired_gas.iter().find_map(|c| match c.kind.as_str() {
            "gas_ambient" => analysis_map::eval_fn0(p.project, p.case, c, "p"),
            "gas_volume" | "gas_combustor" => analysis_map::eval_fn0(p.project, p.case, c, "p0"),
            _ => None,
        });
        if let Some(pv) = p_wired.filter(|&v| v > 0.0) {
            pr = pv;
        } else if !analysis_map::has_non_default_param(p.comp, "p0")
            && let Some(gs) = gas_setup_comp
            && analysis_map::has_non_default_param(gs, "p_amb")
            && let Some(pv) = analysis_map::eval_explicit_num(p.project, p.case, gs, "p_amb").filter(|&v| v > 0.0)
        {
            pr = pv;
        }
    }
    if !(t > 0.0) || !(pr > 0.0) {
        return Err(format!("{name}: temperature and pressure must be positive"));
    }
    let phi = p.num("phi")?;
    if !(phi > 0.0) {
        return Err(format!("{name}: the equivalence ratio must be positive"));
    }
    let mx = Mixture {
        file,
        phase,
        mech,
        comp: p.choice("comp"),
        fuel: p.text("fuel"),
        oxidizer: p.text("oxidizer"),
        x: p.text("x"),
        phi,
        t,
        p: pr,
    };
    mx.y(phi).map_err(|e| format!("{name}: {e}"))?;
    Ok(mx)
}

impl Mixture {
    /// Mass fractions of the mixture at equivalence ratio `phi` (used by the fuel–air modes only).
    pub(super) fn y(&self, phi: f64) -> Result<Vec<f64>, String> {
        let m = &self.mech;
        match self.comp.as_str() {
            c if c == COMP_MODES[0] => m.fuel_air(&self.fuel, &self.oxidizer, phi),
            c if c == COMP_MODES[1] => m.y_of_x(&self.oxidizer),
            c if c == COMP_MODES[2] => {
                m.fuel_air(&self.fuel, &self.oxidizer, phi).and_then(|y| m.complete_combustion(&y))
            }
            c if c == COMP_MODES[3] => m.y_of_x(&self.x),
            _ => m.y_of_y(&self.x),
        }
    }
    fn fuel_air(&self) -> bool {
        self.comp == COMP_MODES[0] || self.comp == COMP_MODES[2]
    }
    pub(super) fn gas(&self) -> Result<Gas, String> {
        if !cantera::available() {
            return Err(format!("the Cantera library is not available: this study {NEEDS_CANTERA}"));
        }
        Gas::new(&self.file, &self.phase)
    }
    fn gas_opt(&self) -> Result<Option<Gas>, String> {
        if cantera::available() { Gas::new(&self.file, &self.phase).map(Some) } else { Ok(None) }
    }
    pub(super) fn cantera_species(&self, g: &Gas) -> Result<(), String> {
        if g.n_species() != self.mech.n() {
            return Err(format!(
                "{}: the species of the thermodynamic data ({}) and of Cantera ({}) differ",
                self.file,
                self.mech.n(),
                g.n_species()
            ));
        }
        // compositions are passed to Cantera by index: the species order must agree
        if let Some((a, b)) = self.mech.names().iter().zip(g.species_names()).find(|(a, b)| **a != *b) {
            return Err(format!(
                "{}: the species order of the thermodynamic data ({a}) and of Cantera ({b}) differ; list the phase's species explicitly in the mechanism file",
                self.file
            ));
        }
        Ok(())
    }
    pub(super) fn cantera_kinetics_species(&self, kg: &KineticsGas) -> Result<(), String> {
        if kg.n_species() != self.mech.n() {
            return Err(format!(
                "{}: the species of the thermodynamic data ({}) and of Cantera ({}) differ",
                self.file,
                self.mech.n(),
                kg.n_species()
            ));
        }
        if let Some((a, b)) = self.mech.names().iter().zip(kg.species_names()).find(|(a, b)| **a != *b) {
            return Err(format!(
                "{}: the species order of the thermodynamic data ({a}) and of Cantera ({b}) differ; list the phase's species explicitly in the mechanism file",
                self.file
            ));
        }
        Ok(())
    }
}

/// Species of a list "CO2, H2O" with their index in the mechanism.
pub(super) fn species(mech: &Mech, list: &str, who: &str) -> Result<Vec<(String, usize)>, String> {
    let mut v = vec![];
    for tok in list.split([',', ';']).flat_map(|t| t.split_whitespace()) {
        let k = mech.index(tok).ok_or_else(|| format!("{who}: species '{tok}' is not in the mechanism"))?;
        v.push((mech.species[k].name.clone(), k));
    }
    Ok(v)
}

pub(super) fn grid(a: f64, b: f64, n: usize, log: bool) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    (0..n)
        .map(|i| {
            let f = i as f64 / (n - 1) as f64;
            if log { a * (b / a).powf(f) } else { a + (b - a) * f }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Var {
    Phi,
    T,
    P,
}

impl Var {
    fn name(self) -> &'static str {
        match self {
            Var::Phi => "φ",
            Var::T => "T",
            Var::P => "p",
        }
    }
    fn unit(self) -> &'static str {
        match self {
            Var::Phi => "-",
            Var::T => "K",
            Var::P => "Pa",
        }
    }
}

struct Sweep {
    var: Var,
    vals: Vec<f64>,
}

impl Sweep {
    fn parse(p: &P, any: bool) -> Result<Sweep, String> {
        let name = &p.comp.name;
        let var = if !any {
            Var::T
        } else {
            match p.choice("sweep").as_str() {
                SW_T => Var::T,
                SW_P => Var::P,
                _ => Var::Phi,
            }
        };
        let (a, b) = match var {
            Var::Phi => (p.num("phi_a")?, p.num("phi_b")?),
            Var::T => (p.num("t_a")?, p.num("t_b")?),
            Var::P => (p.num("p_a")?, p.num("p_b")?),
        };
        let n = p.int("n")?;
        if !(1..=2000).contains(&n) {
            return Err(format!("{name}: the number of points must be between 1 and 2000"));
        }
        if !(a > 0.0) || !(b > 0.0) {
            return Err(format!("{name}: the sweep range must be positive"));
        }
        let log = p.boolean("log");
        Ok(Sweep { var, vals: grid(a, b, n as usize, log) })
    }
}

// ---- model check and run ------------------------------------------------------------------------------------------

/// Model check of the chemistry components: attribute errors (found by parsing exactly as the run does) and
/// missing Cantera.
pub fn check(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_chem(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: true, comp: id, conn: None, msg: m })
    };
    let warn = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: false, comp: id, conn: None, msg: m })
    };
    // heat transfer components (th_*) and gas supply / setup items wired to chem_* may accompany chemistry studies
    if let Some(c) = project.components.iter().find(|c| {
        !is_chem(&c.kind)
            && !crate::thermal_net::is_thermal(&c.kind)
            && !analysis_map::is_passive_map_companion(&c.kind)
            && !analysis_map::is_wired_to_analysis_matching(project, c.id, is_chem)
    }) {
        err(out, Some(c.id), "chemistry components (chem_*) can only be combined with heat transfer components (th_*) or gas supply/setup components wired to them on the model map".into());
    }
    if comps.iter().filter(|c| c.kind == "chem_reactor").count() > 1 {
        err(
            out,
            comps.iter().filter(|c| c.kind == "chem_reactor").nth(1).map(|c| c.id),
            "only one Reactor Time History per model (its time histories are the model's channels)".into(),
        );
    }

    let cs = &project.study.chem;
    let has_kinetics = comps.iter().any(|c| matches!(c.kind.as_str(), "chem_ignition" | "chem_reactor"));
    if has_kinetics {
        if cs.rtol > 1e-5 || cs.atol > 1e-10 {
            let r_str = if cs.rtol > 0.0 { crate::model::fmt_sci(cs.rtol) } else { "default (1e-9)".to_string() };
            let a_str = if cs.atol > 0.0 { crate::model::fmt_sci(cs.atol) } else { "default (1e-15)".to_string() };
            warn(
                out,
                None,
                format!(
                    "Run Setup → Chemistry: loose ODE tolerances (rtol = {r_str}, atol = {a_str}) corrupt trace radical mass fractions during stiff induction and shift ignition delay / species histories; use 0 (defaults: rtol = 1e-9, atol = 1e-15) or tighten to rtol ≤ 1e-6 and atol ≤ 1e-12"
                ),
            );
        }
        if cs.rtol > 0.0 && cs.rtol < 1e-13 {
            warn(
                out,
                None,
                format!(
                    "Run Setup → Chemistry: rtol = {} is near IEEE-754 double precision (~2.2e-16), which stalls CVODES error control or forces excessive Jacobian factorizations; use 0 (default 1e-9) or ≥ 1e-12",
                    crate::model::fmt_sci(cs.rtol)
                ),
            );
        }
    }
    if comps.iter().any(|c| c.kind == "chem_flame") {
        let ratio = if cs.flame_ratio > 0.0 { cs.flame_ratio } else { 10.0 };
        let slope = if cs.flame_slope > 0.0 { cs.flame_slope } else { 0.08 };
        let curve = if cs.flame_curve > 0.0 { cs.flame_curve } else { 0.1 };
        if ratio > 20.0 || slope > 0.25 || curve > 0.30 {
            warn(
                out,
                None,
                format!(
                    "Run Setup → Chemistry: coarse 1D flame grid-refinement criteria (ratio = {}, slope = {}, curve = {}) under-resolve the thin reaction zone, introducing numerical diffusion that biases laminar flame speed S_L; keep ratio ≤ 10, slope ≤ 0.10 and curve ≤ 0.15 (defaults: 10 / 0.08 / 0.1)",
                    crate::model::fmt_num(ratio),
                    crate::model::fmt_num(slope),
                    crate::model::fmt_num(curve)
                ),
            );
        }
    }
    if comps.iter().any(|c| c.kind == "chem_ignition") && cs.ign_rise > 0.0 && cs.ign_rise < 50.0 {
        warn(
            out,
            None,
            format!(
                "Run Setup → Chemistry: ignition temperature-rise threshold {} K is very small: numerical noise or low-temperature cool-flame bumps can prematurely trigger the ignition detector; use 200–500 K (default 400 K)",
                crate::model::fmt_num(cs.ign_rise)
            ),
        );
    }

    for c in comps {
        let p = P { comp: c, project, case: 0 };
        let r = match c.kind.as_str() {
            "chem_equilibrium" => Equilibrium::parse(&p).map(|_| ()),
            "chem_properties" => Properties::parse(&p).map(|_| ()),
            "chem_transport" => Transport::parse(&p).map(|_| ()),
            "chem_ignition" => Ignition::parse(&p).map(|_| ()),
            "chem_flame" => Flame::parse(&p).map(|_| ()),
            "chem_reactor" => {
                let wired = heat_wired(project, c.id);
                if wired && project.study.kind != crate::model::StudyKind::Transient {
                    err(out, Some(c.id), "the 'heat' interface is wired: the reactor is stepped together with the thermal network, which needs the Transient study".into());
                }
                Reactor::parse(&p).map(|rx| {
                    if wired && !rx.is_closed() {
                        err(
                            out,
                            Some(c.id),
                            "the 'heat' interface only couples closed constant-volume or constant-pressure reactors to a thermal network".into(),
                        );
                    }
                    if !wired && rx.mode != ReactorKind::PsrSteady && rx.n < 50 {
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "only {} output points for the reactor time history: sharp ignition fronts can fall between samples, biasing peak heat-release rate and reaction-path snapshots; use at least 200 points (default 500)",
                                rx.n
                            ),
                        );
                    }
                    if wired
                        && rx.is_closed()
                        && project.study.kind == crate::model::StudyKind::Transient
                        && project.study.dt > 0.0
                        && rx.ua_wired > 0.0
                        && let Ok(y) = rx.m.y(rx.m.phi)
                    {
                        let w = rx.m.mech.mean_w(&y);
                        let r_sp = 8314.462618 / w.max(1e-6);
                        let rho = rx.m.p / (r_sp * rx.m.t);
                        let mass = rho * rx.volume;
                        let cp = rx.m.mech.mix(&y).cp(rx.m.t);
                        let tau_wall = mass * cp / rx.ua_wired;
                        if tau_wall.is_finite() && tau_wall > 0.0 && project.study.dt > 0.2 * tau_wall {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "coupled reactor–wall step dt = {} s exceeds 20 % of the gas wall-cooling time constant m·c_p/(h·A) ≈ {} s: holding wall temperature constant across the step introduces first-order operator-splitting lag and temperature overshoot; use dt ≤ {} s",
                                    crate::model::fmt_sci(project.study.dt),
                                    crate::model::fmt_sci(tau_wall),
                                    crate::model::fmt_sci(0.2 * tau_wall)
                                ),
                            );
                        }
                    }
                })
            }
            k => Err(format!("unknown chemistry component '{k}'")),
        };
        if let Err(e) = r {
            err(out, Some(c.id), e.strip_prefix(&format!("{}: ", c.name)).unwrap_or(&e).to_string());
        }
    }
}

pub(super) struct Ctx<'a> {
    pub(super) cancel: &'a AtomicBool,
    log: &'a mut dyn FnMut(String),
    /// fraction of the component done
    pub(super) prog: &'a mut dyn FnMut(f32),
    /// numerical settings of the Run Setup
    pub(super) set: &'a crate::model::ChemSettings,
}

impl Ctx<'_> {
    pub(super) fn stop(&self) -> Result<(), String> {
        if self.cancel.load(Ordering::Relaxed) { Err(STOPPED.to_string()) } else { Ok(()) }
    }
    pub(super) fn say(&mut self, s: String) {
        (self.log)(s)
    }
}

/// Runs the chemistry components of the project (curves, channels and metrics go to `res`).
pub fn run(
    project: &Project,
    case: usize,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_chem(&c.kind)).collect();
    let n = comps.len().max(1) as f32;
    for (i, c) in comps.iter().enumerate() {
        let p = P { comp: c, project, case };
        let mut prog = |f: f32| progress((i as f32 + f) / n);
        let mut cx = Ctx { cancel, log, prog: &mut prog, set: &project.study.chem };
        cx.say(format!("{}: {} …", c.name, crate::library::def(&c.kind).map(|d| d.name).unwrap_or("chemistry study")));
        let t0 = std::time::Instant::now();
        let before = res.curves.len();
        match c.kind.as_str() {
            "chem_equilibrium" => Equilibrium::parse(&p)?.run(&mut cx, res)?,
            "chem_properties" => Properties::parse(&p)?.run(&mut cx, res)?,
            "chem_transport" => Transport::parse(&p)?.run(&mut cx, res)?,
            "chem_ignition" => Ignition::parse(&p)?.run(&mut cx, res)?,
            "chem_flame" => Flame::parse(&p)?.run(&mut cx, res)?,
            "chem_reactor" => {
                let rx = Reactor::parse(&p)?;
                // with the 'heat' interface wired the reactor runs together with the thermal network
                if heat_wired(project, c.id) {
                    rx.run_coupled(project, case, c.id, &mut cx, res)?
                } else {
                    rx.run(&mut cx, res)?
                }
            }
            k => return Err(format!("unknown chemistry component '{k}'")),
        }
        cx.say(format!(
            "{}: done in {:.2} s ({} curves)",
            c.name,
            t0.elapsed().as_secs_f64(),
            res.curves.len() - before
        ));
    }
    progress(1.0);
    Ok(())
}

fn curve(
    res: &mut CaseResult,
    comp: &str,
    name: &str,
    x_name: &str,
    x_unit: &str,
    unit: &str,
    x: Vec<f64>,
    y: Vec<f64>,
    log_y: bool,
) {
    res.curves.push(Curve {
        comp: comp.into(),
        name: name.into(),
        x_name: x_name.into(),
        x_unit: x_unit.into(),
        unit: unit.into(),
        x,
        y,
        log_x: false,
        log_y,
        domain: CurveDomain::Chemistry,
    });
}

pub(super) fn metric(res: &mut CaseResult, comp: &str, name: &str, v: f64, unit: &str) {
    res.metrics.push((comp.into(), name.into(), v, unit.into()));
}

/// (mixture, state) at the point `v` of the swept variable.
fn point(m: &Mixture, var: Var, v: f64) -> Result<(Vec<f64>, f64, f64), String> {
    let (phi, t, p) = match var {
        Var::Phi => (v, m.t, m.p),
        Var::T => (m.phi, v, m.p),
        Var::P => (m.phi, m.t, v),
    };
    Ok((m.y(phi)?, t, p))
}

/// Last point of the curve with the largest y: (x, y).
fn peak(x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    x.iter()
        .zip(y)
        .filter(|(_, b)| b.is_finite())
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(a, b)| (*a, *b))
}

// ---- equilibrium --------------------------------------------------------------------------------------------------

struct Equilibrium {
    name: String,
    m: Mixture,
    sw: Sweep,
    mode: String,
    sp: Vec<(String, usize)>,
}

impl Equilibrium {
    fn parse(p: &P) -> Result<Self, String> {
        let m = mixture(p)?;
        let sw = Sweep::parse(p, true)?;
        if sw.var == Var::Phi && !m.fuel_air() {
            return Err(format!(
                "{}: sweeping the equivalence ratio needs the composition 'Fuel–air mixture' (or its burned mixture)",
                p.comp.name
            ));
        }
        let sp = species(&m.mech, &p.text("species"), &p.comp.name)?;
        Ok(Equilibrium { name: p.comp.name.clone(), mode: p.choice("mode"), m, sw, sp })
    }

    fn run(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let Equilibrium { name, m, sw, mode, sp } = self;
        let gas = m.gas_opt()?;
        if let Some(g) = &gas {
            m.cantera_species(g)?;
        } else {
            cx.say(format!(
                "{name}: Cantera is not available: complete combustion without dissociation replaces the equilibrium"
            ));
        }
        let n = sw.vals.len();
        let mut tt = Vec::with_capacity(n);
        let mut pp = Vec::with_capacity(if mode == EQ_UV { n } else { 0 });
        let mut xs: Vec<Vec<f64>> = vec![Vec::with_capacity(n); sp.len()];
        let n_workers = if gas.is_some() && n >= 2 { chem_worker_count(n) } else { 1 };
        if n_workers >= 2 {
            drop(gas);
            let cancel = cx.cancel;
            let eval_rows: Result<Vec<(f64, Option<f64>, Vec<f64>)>, String> =
                crate::exec::run_with_threads(n_workers, || {
                    sw.vals
                        .par_iter()
                        .map_init(
                            || m.gas(),
                            |gas_res, &v| {
                                if cancel.load(Ordering::Relaxed) {
                                    return Err(STOPPED.to_string());
                                }
                                let g = gas_res.as_ref().map_err(|e| e.clone())?;
                                crate::exec::with_thread_budget(Some(1), || {
                                    let (y, t, p) = point(&m, sw.var, v)?;
                                    let (mname, second) = if mode == EQ_HP {
                                        ("HP", p)
                                    } else if mode == EQ_TP {
                                        ("TP", p)
                                    } else {
                                        ("UV", g.props(t, p, &y)?.rho)
                                    };
                                    let (te, ye) = g.equilibrate(mname, t, second, &y).map_err(|e| {
                                        format!("{name}: equilibrium at {} = {} failed: {e}", sw.var.name(), v)
                                    })?;
                                    let xe = m.mech.y_to_x(&ye);
                                    let sp_x: Vec<f64> = sp.iter().map(|&(_, k)| xe[k]).collect();
                                    let pe = if mode == EQ_UV {
                                        let rho = p / (m.mech.mix(&y).r * t);
                                        Some(rho * m.mech.mix(&ye).r * te)
                                    } else {
                                        None
                                    };
                                    Ok((te, pe, sp_x))
                                })
                            },
                        )
                        .collect()
                });
            for (te, pe, sp_x) in eval_rows? {
                for (j, xj) in sp_x.into_iter().enumerate() {
                    xs[j].push(xj);
                }
                tt.push(te);
                if let Some(pval) = pe {
                    pp.push(pval);
                }
            }
            (cx.prog)(1.0);
        } else {
            for (i, &v) in sw.vals.iter().enumerate() {
                cx.stop()?;
                let (y, t, p) = point(&m, sw.var, v)?;
                let (te, ye) = match &gas {
                    Some(g) => {
                        let (mname, second) = if mode == EQ_HP {
                            ("HP", p)
                        } else if mode == EQ_TP {
                            ("TP", p)
                        } else {
                            ("UV", g.props(t, p, &y)?.rho)
                        };
                        g.equilibrate(mname, t, second, &y)
                            .map_err(|e| format!("{name}: equilibrium at {} = {} failed: {e}", sw.var.name(), v))?
                    }
                    None => {
                        let yb = m.mech.complete_combustion(&y)?;
                        let (mu, mb) = (m.mech.mix(&y), m.mech.mix(&yb));
                        let te = if mode == EQ_HP {
                            mb.t_from_h(mu.h(t), t.max(1000.0))
                        } else if mode == EQ_TP {
                            t
                        } else {
                            mb.t_from_e(mu.e(t), t.max(1000.0))
                        };
                        (te, yb)
                    }
                };
                let xe = m.mech.y_to_x(&ye);
                for (j, (_, k)) in sp.iter().enumerate() {
                    xs[j].push(xe[*k]);
                }
                tt.push(te);
                if mode == EQ_UV {
                    // ideal gas at the initial density
                    let rho = p / (m.mech.mix(&y).r * t);
                    pp.push(rho * m.mech.mix(&ye).r * te);
                }
                (cx.prog)((i + 1) as f32 / n as f32);
            }
        }
        let (xn, xu) = (sw.var.name(), sw.var.unit());
        let tname = if mode == EQ_TP { "T" } else { "T_eq" };
        if mode != EQ_TP || sw.var != Var::T {
            curve(res, &name, tname, xn, xu, "K", sw.vals.clone(), tt.clone(), false);
        }
        if mode == EQ_UV {
            curve(res, &name, "p_eq", xn, xu, "Pa", sw.vals.clone(), pp, false);
        }
        for ((s, _), x) in sp.iter().zip(xs) {
            curve(res, &name, &format!("X_{s}"), xn, xu, "-", sw.vals.clone(), x, true);
        }
        if mode != EQ_TP {
            if let Some((xp, tp)) = peak(&sw.vals, &tt) {
                metric(res, &name, "T_max", tp, "K");
                metric(res, &name, &format!("{xn} at T_max"), xp, xu);
                cx.say(format!("{name}: peak equilibrium temperature {tp:.1} K at {xn} = {xp:.4} {xu}"));
            }
            if n == 1 {
                metric(res, &name, "T_eq", tt[0], "K");
            }
        }
        Ok(())
    }
}

// ---- thermodynamic properties -------------------------------------------------------------------------------------

struct Properties {
    name: String,
    m: Mixture,
    sw: Sweep,
    equilibrium: bool,
}

impl Properties {
    fn parse(p: &P) -> Result<Self, String> {
        let m = mixture(p)?;
        let sw = Sweep::parse(p, false)?;
        let equilibrium = p.choice("state") == STATE_EQ;
        Ok(Properties { name: p.comp.name.clone(), m, sw, equilibrium })
    }

    fn run(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let Properties { name, m, sw, equilibrium } = self;
        let gas = m.gas_opt()?;
        if equilibrium && gas.is_none() {
            return Err(format!("{name}: equilibrium composition {NEEDS_CANTERA}"));
        }
        if gas.is_none() {
            cx.say(format!("{name}: Cantera is not available: built-in NASA-7 thermodynamics, no entropy"));
        }
        if let Some(g) = &gas {
            m.cantera_species(g)?;
        }
        let y0 = m.y(m.phi)?;
        let n = sw.vals.len();
        let has_cantera = gas.is_some();
        // rho, cp, cv, h, s, W, gamma, a, cp(frozen)
        let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n); 9];
        let par_thresh = if equilibrium { 2 } else { 16 };
        let n_workers = if has_cantera && n >= par_thresh { chem_worker_count(n) } else { 1 };
        if n_workers >= 2 {
            drop(gas);
            let cancel = cx.cancel;
            let rows: Result<Vec<[f64; 9]>, String> = crate::exec::run_with_threads(n_workers, || {
                sw.vals
                    .par_iter()
                    .map_init(
                        || m.gas(),
                        |gas_res, &t| {
                            if cancel.load(Ordering::Relaxed) {
                                return Err(STOPPED.to_string());
                            }
                            let g = gas_res.as_ref().map_err(|e| e.clone())?;
                            crate::exec::with_thread_budget(Some(1), || {
                                let eqy = |tv: f64| -> Result<Vec<f64>, String> {
                                    Ok(g.equilibrate("TP", tv, m.p, &y0)
                                        .map_err(|e| format!("{name}: equilibrium at {tv} K failed: {e}"))?
                                        .1)
                                };
                                let y = if equilibrium { eqy(t)? } else { y0.clone() };
                                let pr = g.props(t, m.p, &y)?;
                                let mut cp = pr.cp;
                                if equilibrium {
                                    let dt = (1e-3 * t).max(0.5);
                                    let (tl, th) = (t - dt, t + dt);
                                    let (hl, hh) = (g.props(tl, m.p, &eqy(tl)?)?.h, g.props(th, m.p, &eqy(th)?)?.h);
                                    cp = (hh - hl) / (th - tl);
                                }
                                Ok([pr.rho, cp, pr.cv, pr.h, pr.s, pr.w, pr.gamma, pr.sound, pr.cp])
                            })
                        },
                    )
                    .collect()
            });
            for row in rows? {
                for (c, v) in cols.iter_mut().zip(row) {
                    c.push(v);
                }
            }
            (cx.prog)(1.0);
        } else {
            for (i, &t) in sw.vals.iter().enumerate() {
                cx.stop()?;
                let row: [f64; 9] = match &gas {
                    Some(g) => {
                        let eqy = |t: f64| -> Result<Vec<f64>, String> {
                            Ok(g.equilibrate("TP", t, m.p, &y0)
                                .map_err(|e| format!("{name}: equilibrium at {t} K failed: {e}"))?
                                .1)
                        };
                        let y = if equilibrium { eqy(t)? } else { y0.clone() };
                        let pr = g.props(t, m.p, &y)?;
                        let mut cp = pr.cp;
                        if equilibrium {
                            // equilibrium specific heat: dh/dT along the equilibrium composition
                            let dt = (1e-3 * t).max(0.5);
                            let (tl, th) = (t - dt, t + dt);
                            let (hl, hh) = (g.props(tl, m.p, &eqy(tl)?)?.h, g.props(th, m.p, &eqy(th)?)?.h);
                            cp = (hh - hl) / (th - tl);
                        }
                        [pr.rho, cp, pr.cv, pr.h, pr.s, pr.w, pr.gamma, pr.sound, pr.cp]
                    }
                    None => {
                        let mx = m.mech.mix(&y0);
                        let rho = m.p / (mx.r * t);
                        [
                            rho,
                            mx.cp(t),
                            mx.cv(t),
                            mx.h(t),
                            f64::NAN,
                            m.mech.mean_w(&y0),
                            mx.gamma(t),
                            mx.sound(t),
                            mx.cp(t),
                        ]
                    }
                };
                for (c, v) in cols.iter_mut().zip(row) {
                    c.push(v);
                }
                (cx.prog)((i + 1) as f32 / n as f32);
            }
        }
        let x = sw.vals.clone();
        let cpn = if equilibrium { "cp (equilibrium)" } else { "cp" };
        curve(res, &name, "ρ", "T", "K", "kg/m³", x.clone(), cols[0].clone(), false);
        curve(res, &name, cpn, "T", "K", "J/(kg·K)", x.clone(), cols[1].clone(), false);
        if equilibrium {
            curve(res, &name, "cp (frozen composition)", "T", "K", "J/(kg·K)", x.clone(), cols[8].clone(), false);
        }
        curve(res, &name, "cv (frozen composition)", "T", "K", "J/(kg·K)", x.clone(), cols[2].clone(), false);
        curve(res, &name, "h", "T", "K", "kJ/kg", x.clone(), cols[3].iter().map(|v| v / 1e3).collect(), false);
        if has_cantera {
            curve(res, &name, "s", "T", "K", "kJ/(kg·K)", x.clone(), cols[4].iter().map(|v| v / 1e3).collect(), false);
        }
        curve(res, &name, "W (mean molar mass)", "T", "K", "kg/kmol", x.clone(), cols[5].clone(), false);
        curve(res, &name, "γ (frozen)", "T", "K", "-", x.clone(), cols[6].clone(), false);
        curve(res, &name, "a (frozen sound speed)", "T", "K", "m/s", x.clone(), cols[7].clone(), false);
        // the value nearest to 300 K as metrics
        if let Some(i) = (0..n).min_by(|a, b| (x[*a] - 300.0).abs().partial_cmp(&(x[*b] - 300.0).abs()).unwrap()) {
            let t = x[i];
            metric(res, &name, &format!("cp at {t:.0} K"), cols[1][i], "J/(kg·K)");
            metric(res, &name, &format!("γ at {t:.0} K"), cols[6][i], "-");
            metric(res, &name, &format!("sound speed at {t:.0} K"), cols[7][i], "m/s");
        }
        Ok(())
    }
}

// ---- transport ----------------------------------------------------------------------------------------------------

struct Transport {
    name: String,
    m: Mixture,
    sw: Sweep,
    sp: Vec<(String, usize)>,
}

/// Mixture of a study that needs transport properties: rejects a mechanism file without transport data.
fn mixture_with_transport(p: &P) -> Result<Mixture, String> {
    let m = mixture(p)?;
    if lacks_transport_data(&m.file) {
        return Err(format!(
            "{}: the mechanism file '{}' has no transport data (no transport model and no species transport parameters), so viscosity, conductivity, diffusion and flame speeds cannot be computed with it; use a mechanism with transport data such as gri30.yaml or h2o2.yaml, or a custom file that carries it",
            p.comp.name, m.file
        ));
    }
    Ok(m)
}

impl Transport {
    fn parse(p: &P) -> Result<Self, String> {
        let m = mixture_with_transport(p)?;
        let sw = Sweep::parse(p, false)?;
        let sp = species(&m.mech, &p.text("species"), &p.comp.name)?;
        Ok(Transport { name: p.comp.name.clone(), m, sw, sp })
    }

    fn run(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let Transport { name, m, sw, sp } = self;
        let g = m.gas()?;
        m.cantera_species(&g)?;
        let y = m.y(m.phi)?;
        let n = sw.vals.len();
        let (mut mu, mut lam, mut pr, mut nu, mut al) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut d: Vec<Vec<f64>> = vec![Vec::with_capacity(n); sp.len()];
        let mut le: Vec<Vec<f64>> = vec![Vec::with_capacity(n); sp.len()];
        let par_thresh = if sp.is_empty() { 8 } else { 4 };
        let n_workers = if n >= par_thresh { chem_worker_count(n) } else { 1 };
        if n_workers >= 2 {
            drop(g);
            let cancel = cx.cancel;
            let rows: Result<Vec<([f64; 5], Vec<(f64, f64)>)>, String> =
                crate::exec::run_with_threads(n_workers, || {
                    sw.vals
                        .par_iter()
                        .map_init(
                            || m.gas(),
                            |gas_res, &t| {
                                if cancel.load(Ordering::Relaxed) {
                                    return Err(STOPPED.to_string());
                                }
                                let gw = gas_res.as_ref().map_err(|e| e.clone())?;
                                crate::exec::with_thread_budget(Some(1), || {
                                    let (mi, li) = gw.transport(t, m.p, &y).map_err(|e| format!("{name}: {e}"))?;
                                    let st = gw.props(t, m.p, &y)?;
                                    let alpha = li / (st.rho * st.cp);
                                    let mut sp_dl = Vec::with_capacity(sp.len());
                                    if !sp.is_empty() {
                                        let dd = gw.mix_diff(t, m.p, &y)?;
                                        for &(_, k) in &sp {
                                            sp_dl.push((dd[k], alpha / dd[k]));
                                        }
                                    }
                                    Ok(([mi, li, mi * st.cp / li, mi / st.rho, alpha], sp_dl))
                                })
                            },
                        )
                        .collect()
                });
            for (vals5, sp_dl) in rows? {
                mu.push(vals5[0]);
                lam.push(vals5[1]);
                pr.push(vals5[2]);
                nu.push(vals5[3]);
                al.push(vals5[4]);
                for (j, (dj, lej)) in sp_dl.into_iter().enumerate() {
                    d[j].push(dj);
                    le[j].push(lej);
                }
            }
            (cx.prog)(1.0);
        } else {
            for (i, &t) in sw.vals.iter().enumerate() {
                cx.stop()?;
                let (mi, li) = g.transport(t, m.p, &y).map_err(|e| format!("{name}: {e}"))?;
                let st = g.props(t, m.p, &y)?;
                let alpha = li / (st.rho * st.cp);
                mu.push(mi);
                lam.push(li);
                pr.push(mi * st.cp / li);
                nu.push(mi / st.rho);
                al.push(alpha);
                if !sp.is_empty() {
                    let dd = g.mix_diff(t, m.p, &y)?;
                    for (j, (_, k)) in sp.iter().enumerate() {
                        d[j].push(dd[*k]);
                        le[j].push(alpha / dd[*k]);
                    }
                }
                (cx.prog)((i + 1) as f32 / n as f32);
            }
        }
        let x = sw.vals.clone();
        curve(res, &name, "μ (viscosity)", "T", "K", "Pa·s", x.clone(), mu.clone(), false);
        curve(res, &name, "λ (thermal conductivity)", "T", "K", "W/(m·K)", x.clone(), lam.clone(), false);
        curve(res, &name, "Pr", "T", "K", "-", x.clone(), pr.clone(), false);
        curve(res, &name, "ν = μ/ρ (kinematic viscosity)", "T", "K", "m²/s", x.clone(), nu, false);
        curve(res, &name, "α = λ/(ρ·cp) (thermal diffusivity)", "T", "K", "m²/s", x.clone(), al, false);
        for (j, (s, _)) in sp.iter().enumerate() {
            curve(res, &name, &format!("D_{s} (mixture-averaged)"), "T", "K", "m²/s", x.clone(), d[j].clone(), false);
            curve(res, &name, &format!("Le_{s}"), "T", "K", "-", x.clone(), le[j].clone(), false);
        }
        if let Some(i) = (0..n).min_by(|a, b| (x[*a] - 300.0).abs().partial_cmp(&(x[*b] - 300.0).abs()).unwrap()) {
            let t = x[i];
            metric(res, &name, &format!("μ at {t:.0} K"), mu[i], "Pa·s");
            metric(res, &name, &format!("λ at {t:.0} K"), lam[i], "W/(m·K)");
            metric(res, &name, &format!("Pr at {t:.0} K"), pr[i], "-");
        }
        Ok(())
    }
}

// ---- ignition delay -----------------------------------------------------------------------------------------------

struct Ignition {
    name: String,
    m: Mixture,
    sw: Sweep,
    constant_p: bool,
    t_max: f64,
    arrhenius: bool,
}

impl Ignition {
    fn parse(p: &P) -> Result<Self, String> {
        let m = mixture(p)?;
        let sw = Sweep::parse(p, false)?;
        let t_max = p.num("t_max")?;
        if !(t_max > 0.0) {
            return Err(format!("{}: the longest time must be positive", p.comp.name));
        }
        Ok(Ignition {
            name: p.comp.name.clone(),
            m,
            sw,
            constant_p: p.choice("reactor") == R_CP,
            t_max,
            arrhenius: p.choice("xaxis") == X_ARR,
        })
    }

    fn run(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let Ignition { name, m, sw, constant_p, t_max, arrhenius } = self;
        let g = m.gas()?;
        m.cantera_species(&g)?;
        let y = m.y(m.phi)?;
        let n = sw.vals.len();
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n);
        let n_workers = chem_worker_count(n);
        if n_workers >= 2 {
            drop(g);
            let cancel = cx.cancel;
            let set = cx.set;
            let rows: Result<Vec<(f64, Option<f64>)>, String> = crate::exec::run_with_threads(n_workers, || {
                sw.vals
                    .par_iter()
                    .map_init(
                        || m.gas(),
                        |gas_res, &t| {
                            if cancel.load(Ordering::Relaxed) {
                                return Err(STOPPED.to_string());
                            }
                            let gw = gas_res.as_ref().map_err(|e| e.clone())?;
                            crate::exec::with_thread_budget(Some(1), || {
                                let tau = gw
                                    .ignition_delay_mode(constant_p, t, m.p, &y, t_max, set)
                                    .map_err(|e| format!("{name}: ignition at {t} K failed: {e}"))?;
                                Ok((t, tau))
                            })
                        },
                    )
                    .collect()
            });
            for (t, tau_opt) in rows? {
                match tau_opt {
                    Some(tau) => pts.push((t, tau)),
                    None => cx.say(format!("{name}: no ignition at {t:.0} K within {t_max} s")),
                }
            }
            (cx.prog)(1.0);
        } else {
            for (i, &t) in sw.vals.iter().enumerate() {
                cx.stop()?;
                match g
                    .ignition_delay_mode(constant_p, t, m.p, &y, t_max, cx.set)
                    .map_err(|e| format!("{name}: ignition at {t} K failed: {e}"))?
                {
                    Some(tau) => pts.push((t, tau)),
                    None => cx.say(format!("{name}: no ignition at {t:.0} K within {t_max} s")),
                }
                (cx.prog)((i + 1) as f32 / n as f32);
            }
        }
        if pts.is_empty() {
            return Err(format!("{name}: the mixture does not ignite at any temperature within {t_max} s"));
        }
        // ascending in the plotted axis
        pts.sort_by(|a, b| {
            let (xa, xb) = if arrhenius { (1000.0 / a.0, 1000.0 / b.0) } else { (a.0, b.0) };
            xa.partial_cmp(&xb).unwrap()
        });
        let x: Vec<f64> = pts.iter().map(|p| if arrhenius { 1000.0 / p.0 } else { p.0 }).collect();
        let tau: Vec<f64> = pts.iter().map(|p| p.1).collect();
        let (xn, xu) = if arrhenius { ("1000/T", "1/K") } else { ("T", "K") };
        curve(res, &name, "τ_ign", xn, xu, "s", x.clone(), tau.clone(), true);
        if pts.len() >= 2 {
            // apparent activation energy: slope of ln τ against 1/T
            let (sx, sy): (f64, f64) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + 1.0 / p.0, a.1 + p.1.ln()));
            let k = pts.len() as f64;
            let (mx, my) = (sx / k, sy / k);
            let num: f64 = pts.iter().map(|p| (1.0 / p.0 - mx) * (p.1.ln() - my)).sum();
            let den: f64 = pts.iter().map(|p| (1.0 / p.0 - mx).powi(2)).sum();
            if den > 0.0 {
                let ea = num / den * 8.314462618e-3;
                metric(res, &name, "E_a (apparent)", ea, "kJ/mol");
                cx.say(format!("{name}: apparent activation energy {ea:.1} kJ/mol"));
            }
        }
        metric(
            res,
            &name,
            "τ_ign at the first temperature",
            pts.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap()).map(|p| p.1).unwrap_or(f64::NAN),
            "s",
        );
        Ok(())
    }
}

// ---- flame speed, burner-stabilized flame & counterflow diffusion flame -------------------------------------------

enum FlameConfig {
    Free {
        sw: Sweep,
        t_ad: bool,
    },
    Burner {
        mdot_flux: f64,
        length: f64,
        sp: Vec<(String, usize)>,
    },
    Counterflow {
        width: f64,
        t_ox: f64,
        mdot_fuel: f64,
        mdot_ox: f64,
        y_fuel: Vec<f64>,
        y_ox: Vec<f64>,
        scales: Vec<f64>,
        sp: Vec<(String, usize)>,
    },
}

struct Flame {
    name: String,
    m: Mixture,
    cfg: FlameConfig,
}

impl Flame {
    fn parse(p: &P) -> Result<Self, String> {
        let name = p.comp.name.clone();
        let m = mixture_with_transport(p)?;
        let mode = p.choice("flame_mode");
        let cfg = if mode == FLAME_BURNER {
            let mdot_flux = p.num("mdot_flux")?;
            let length = p.num("length")?;
            if !(mdot_flux > 0.0) || !(length > 0.0) {
                return Err(format!("{name}: burner mass flux and domain length must be positive"));
            }
            let sp = species(&m.mech, &p.text("species"), &name)?;
            FlameConfig::Burner { mdot_flux, length, sp }
        } else if mode == FLAME_COUNTERFLOW {
            let width = p.num("width")?;
            let t_ox = p.num("T_ox")?;
            let mdot_fuel = p.num("mdot_fuel")?;
            let mdot_ox = p.num("mdot_ox")?;
            let scale_a = p.num("scale_a")?;
            let scale_b = p.num("scale_b")?;
            let n = p.int("n")?;
            if !(width > 0.0) || !(t_ox > 0.0) || !(mdot_fuel > 0.0) || !(mdot_ox > 0.0) {
                return Err(format!(
                    "{name}: counterflow gap width, oxidizer temperature, and nozzle fluxes must be positive"
                ));
            }
            if !(scale_a > 0.0) || !(scale_b > 0.0) || !(1..=200).contains(&n) {
                return Err(format!("{name}: counterflow flux scales must be positive and points between 1 and 200"));
            }
            let y_fuel = m.mech.y_of_x(&m.fuel).map_err(|e| format!("{name}: fuel stream: {e}"))?;
            let y_ox = m.mech.y_of_x(&m.oxidizer).map_err(|e| format!("{name}: oxidizer stream: {e}"))?;
            let scales = if (scale_b - scale_a).abs() <= 1e-12 || n == 1 {
                vec![scale_a]
            } else {
                grid(scale_a, scale_b, n as usize, p.boolean("log"))
            };
            let sp = species(&m.mech, &p.text("species"), &name)?;
            FlameConfig::Counterflow { width, t_ox, mdot_fuel, mdot_ox, y_fuel, y_ox, scales, sp }
        } else {
            let sw = Sweep::parse(p, true)?;
            if sw.var == Var::Phi && !m.fuel_air() {
                return Err(format!("{name}: sweeping the equivalence ratio needs the composition 'Fuel–air mixture'"));
            }
            FlameConfig::Free { sw, t_ad: p.boolean("t_ad") }
        };
        Ok(Flame { name, m, cfg })
    }

    fn run(self, cx: &mut Ctx, res: &mut CaseResult) -> Result<(), String> {
        let Flame { name, m, cfg } = self;
        match cfg {
            FlameConfig::Free { sw, t_ad } => Self::run_free(name, m, sw, t_ad, cx, res),
            FlameConfig::Burner { mdot_flux, length, sp } => Self::run_burner(name, m, mdot_flux, length, sp, cx, res),
            FlameConfig::Counterflow { width, t_ox, mdot_fuel, mdot_ox, y_fuel, y_ox, scales, sp } => {
                Self::run_counterflow(name, m, width, t_ox, mdot_fuel, mdot_ox, y_fuel, y_ox, scales, sp, cx, res)
            }
        }
    }

    fn run_free(
        name: String,
        m: Mixture,
        sw: Sweep,
        t_ad: bool,
        cx: &mut Ctx,
        res: &mut CaseResult,
    ) -> Result<(), String> {
        let g = m.gas()?;
        m.cantera_species(&g)?;
        let n = sw.vals.len();
        let (mut xs, mut sl, mut xt, mut tad) = (vec![], vec![], vec![], vec![]);
        let n_workers = chem_worker_count(n);
        if n_workers >= 2 {
            // Each free-flame point builds an independent Sim1D in omp_ct_flame_speed (no cross-point
            // warm-start), so independent sweep points parallelize cleanly with one Gas per worker.
            drop(g);
            let cancel = cx.cancel;
            let set = cx.set;
            let rows: Result<Vec<(f64, Result<f64, String>, f64, Option<f64>)>, String> =
                crate::exec::run_with_threads(n_workers, || {
                    sw.vals
                        .par_iter()
                        .map_init(
                            || m.gas(),
                            |gas_res, &v| {
                                if cancel.load(Ordering::Relaxed) {
                                    return Err(STOPPED.to_string());
                                }
                                let gw = gas_res.as_ref().map_err(|e| e.clone())?;
                                crate::exec::with_thread_budget(Some(1), || {
                                    let (y, t, p) = point(&m, sw.var, v)?;
                                    let t0 = std::time::Instant::now();
                                    let s_res = gw.flame_speed(t, p, &y, set);
                                    let dt_s = t0.elapsed().as_secs_f64();
                                    let te_opt = if t_ad {
                                        gw.equilibrate("HP", t, p, &y).ok().map(|(te, _)| te)
                                    } else {
                                        None
                                    };
                                    Ok((v, s_res, dt_s, te_opt))
                                })
                            },
                        )
                        .collect()
                });
            for (v, s_res, dt_s, te_opt) in rows? {
                match s_res {
                    Ok(s) if s.is_finite() && s > 0.0 => {
                        cx.say(format!(
                            "{name}: {} = {v:.4} {}: S_L = {:.4} m/s ({:.1} s)",
                            sw.var.name(),
                            sw.var.unit(),
                            s,
                            dt_s
                        ));
                        xs.push(v);
                        sl.push(s);
                    }
                    Ok(s) => cx.say(format!("{name}: {} = {v:.4}: no flame (S_L = {s})", sw.var.name())),
                    Err(e) => cx.say(format!(
                        "{name}: {} = {v:.4}: the flame solver failed ({})",
                        sw.var.name(),
                        e.lines().next().unwrap_or("")
                    )),
                }
                if let Some(te) = te_opt {
                    xt.push(v);
                    tad.push(te);
                }
            }
            (cx.prog)(1.0);
        } else {
            for (i, &v) in sw.vals.iter().enumerate() {
                cx.stop()?;
                let (y, t, p) = point(&m, sw.var, v)?;
                let t0 = std::time::Instant::now();
                match g.flame_speed(t, p, &y, cx.set) {
                    Ok(s) if s.is_finite() && s > 0.0 => {
                        cx.say(format!(
                            "{name}: {} = {v:.4} {}: S_L = {:.4} m/s ({:.1} s)",
                            sw.var.name(),
                            sw.var.unit(),
                            s,
                            t0.elapsed().as_secs_f64()
                        ));
                        xs.push(v);
                        sl.push(s);
                    }
                    Ok(s) => cx.say(format!("{name}: {} = {v:.4}: no flame (S_L = {s})", sw.var.name())),
                    Err(e) => cx.say(format!(
                        "{name}: {} = {v:.4}: the flame solver failed ({})",
                        sw.var.name(),
                        e.lines().next().unwrap_or("")
                    )),
                }
                if t_ad && let Ok((te, _)) = g.equilibrate("HP", t, p, &y) {
                    xt.push(v);
                    tad.push(te);
                }
                (cx.prog)((i + 1) as f32 / n as f32);
            }
        }
        if xs.is_empty() {
            return Err(format!("{name}: the flame solver found no flame in the range"));
        }
        let (xn, xu) = (sw.var.name(), sw.var.unit());
        if let Some((xp, sp)) = peak(&xs, &sl) {
            metric(res, &name, "S_L,max", sp, "m/s");
            metric(res, &name, &format!("{xn} at S_L,max"), xp, xu);
        }
        curve(res, &name, "S_L", xn, xu, "m/s", xs, sl, false);
        if t_ad && !xt.is_empty() {
            curve(res, &name, "T_ad", xn, xu, "K", xt, tad, false);
        }
        Ok(())
    }

    fn run_burner(
        name: String,
        m: Mixture,
        mdot_flux: f64,
        length: f64,
        sp: Vec<(String, usize)>,
        cx: &mut Ctx,
        res: &mut CaseResult,
    ) -> Result<(), String> {
        let kg = KineticsGas::new(&m.file, &m.phase).map_err(|e| format!("{name}: {e}"))?;
        m.cantera_kinetics_species(&kg)?;
        let y_in = m.y(m.phi)?;
        cx.say(format!(
            "{name}: solving burner-stabilized 1D flame (T_b = {:.1} K, p = {:.0} Pa, ṁ″ = {:.4} kg/(m²·s), L = {:.3} m) …",
            m.t, m.p, mdot_flux, length
        ));
        let bf = kg.burner_flame(m.t, m.p, &y_in, mdot_flux, length, 512).map_err(|e| format!("{name}: {e}"))?;
        curve(res, &name, "T", "z", "m", "K", bf.z.clone(), bf.t.clone(), false);
        curve(res, &name, "HRR", "z", "m", "W/m³", bf.z.clone(), bf.hrr.clone(), false);
        for (sname, k) in &sp {
            let yk: Vec<f64> = bf.y.iter().map(|row| row[*k]).collect();
            curve(res, &name, &format!("Y_{sname}"), "z", "m", "-", bf.z.clone(), yk, false);
        }
        metric(res, &name, "T_max", bf.t_max, "K");
        metric(res, &name, "HRR_max", bf.hrr_max, "W/m³");
        metric(res, &name, "z_peak_hrr", bf.z_peak_hrr, "m");
        cx.say(format!(
            "{name}: burner flame solved ({} grid points): T_max = {:.1} K, HRR_max = {:.3e} W/m³ at z = {:.4} m",
            bf.z.len(),
            bf.t_max,
            bf.hrr_max,
            bf.z_peak_hrr
        ));
        (cx.prog)(1.0);
        Ok(())
    }

    fn run_counterflow(
        name: String,
        m: Mixture,
        width: f64,
        t_ox: f64,
        mdot_fuel: f64,
        mdot_ox: f64,
        y_fuel: Vec<f64>,
        y_ox: Vec<f64>,
        scales: Vec<f64>,
        sp: Vec<(String, usize)>,
        cx: &mut Ctx,
        res: &mut CaseResult,
    ) -> Result<(), String> {
        let kg = KineticsGas::new(&m.file, &m.phase).map_err(|e| format!("{name}: {e}"))?;
        m.cantera_kinetics_species(&kg)?;
        if scales.len() == 1 {
            let sc = scales[0];
            cx.say(format!(
                "{name}: solving counterflow diffusion flame (p = {:.0} Pa, L = {:.4} m, ṁ″_f = {:.4}, ṁ″_o = {:.4} kg/(m²·s)) …",
                m.p,
                width,
                mdot_fuel * sc,
                mdot_ox * sc
            ));
            let cf = kg
                .counterflow_flame(m.p, width, m.t, mdot_fuel * sc, &y_fuel, t_ox, mdot_ox * sc, &y_ox, 512)
                .map_err(|e| format!("{name}: {e}"))?;
            curve(res, &name, "T", "z", "m", "K", cf.z.clone(), cf.t.clone(), false);
            for (sname, k) in &sp {
                let yk: Vec<f64> = cf.y.iter().map(|row| row[*k]).collect();
                curve(res, &name, &format!("Y_{sname}"), "z", "m", "-", cf.z.clone(), yk, false);
            }
            let (zs, ts, ys) = super::sorted_flamelet_samples(&cf);
            if zs.len() >= 2 {
                curve(res, &name, "T(Z)", "Z", "-", "K", zs.clone(), ts, false);
                for (sname, k) in &sp {
                    let yk: Vec<f64> = ys.iter().map(|row| row[*k]).collect();
                    curve(res, &name, &format!("Y_{sname}(Z)"), "Z", "-", "-", zs.clone(), yk, false);
                }
            }
            metric(res, &name, "T_max", cf.t_max, "K");
            metric(res, &name, "a_max", cf.strain_max, "1/s");
            if let Some(zst) = cf.z_st {
                metric(res, &name, "Z_st", zst, "-");
            }
            cx.say(format!(
                "{name}: counterflow flame solved ({} grid points): T_max = {:.1} K, a_max = {:.2} 1/s",
                cf.z.len(),
                cf.t_max,
                cf.strain_max
            ));
            (cx.prog)(1.0);
            return Ok(());
        }

        cx.say(format!("{name}: sweeping counterflow diffusion flame across {} flux scales …", scales.len()));
        let sw = kg
            .counterflow_extinction_sweep(m.p, width, m.t, mdot_fuel, &y_fuel, t_ox, mdot_ox, &y_ox, &scales, 512)
            .map_err(|e| format!("{name}: {e}"))?;
        let mut s_pts: Vec<(f64, f64)> = sw.points.iter().map(|pt| (pt.strain_max, pt.t_max)).collect();
        s_pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let strains: Vec<f64> = s_pts.iter().map(|p| p.0).collect();
        let tmaxs: Vec<f64> = s_pts.iter().map(|p| p.1).collect();
        curve(res, &name, "T_max (S-curve)", "a_max", "1/s", "K", strains, tmaxs, false);

        if let Some(first_burn) = sw.points.iter().find(|pt| pt.burning) {
            let (zs, ts, ys) = super::sorted_flamelet_samples(&first_burn.profile);
            if zs.len() >= 2 {
                curve(res, &name, "T(Z)", "Z", "-", "K", zs.clone(), ts, false);
                for (sname, k) in &sp {
                    let yk: Vec<f64> = ys.iter().map(|row| row[*k]).collect();
                    curve(res, &name, &format!("Y_{sname}(Z)"), "Z", "-", "-", zs.clone(), yk, false);
                }
            }
            metric(res, &name, "T_max", first_burn.t_max, "K");
        }
        if let Some(lo) = sw.strain_ext_lower {
            metric(res, &name, "a_max (burning)", lo, "1/s");
        }
        if let Some(a_ext) = sw.strain_extinction {
            metric(res, &name, "a_ext (extinction)", a_ext, "1/s");
            cx.say(format!("{name}: estimated extinction strain rate a_ext ≈ {a_ext:.2} 1/s"));
        }
        (cx.prog)(1.0);
        Ok(())
    }
}

// ---- direct A1–G6 helper entrypoints for scorecard / tests / programmatic studies ---------------------------------

/// Direct ROP evaluation entrypoint for a mechanism at `(t [K], p [Pa], y [-])`.
pub fn run_rop_study(file: &str, phase: &str, t: f64, p: f64, y: &[f64]) -> Result<RopResult, String> {
    KineticsGas::new(file, phase)?.rop(t, p, y)
}

/// Direct CVODES normalized sensitivity entrypoint at `t_end` [s].
pub fn run_sensitivity_study(
    file: &str,
    phase: &str,
    mode: ReactorMode,
    t: f64,
    p_or_rho: f64,
    y: &[f64],
    t_end: f64,
    target_species: Option<usize>,
) -> Result<SensitivityResult, String> {
    KineticsGas::new(file, phase)?.sensitivity(mode, t, p_or_rho, y, t_end, target_species)
}

/// Direct single steady-PSR entrypoint.
pub fn run_psr_study(
    file: &str,
    phase: &str,
    t_in: f64,
    p: f64,
    y_in: &[f64],
    tau_res: f64,
    vol: f64,
    q_loss: f64,
) -> Result<PsrSteadyResult, String> {
    KineticsGas::new(file, phase)?.psr_steady(t_in, p, y_in, tau_res, vol, q_loss)
}

/// Direct multi-reactor steady-PSR tear-stream network entrypoint.
pub fn run_psr_network_study(
    file: &str,
    phase: &str,
    p: f64,
    nodes: &[PsrNodeSpec],
    splits: &[PsrSplit],
    damping: f64,
    max_iters: usize,
    tol_t: f64,
    tol_y: f64,
) -> Result<PsrNetworkResult, String> {
    KineticsGas::new(file, phase)?.psr_network_tear_stream(p, nodes, splits, damping, max_iters, tol_t, tol_y)
}

/// Direct 1D burner-stabilized premixed flame entrypoint.
pub fn run_burner_flame_study(
    file: &str,
    phase: &str,
    t_burner: f64,
    p: f64,
    y_in: &[f64],
    mdot_flux: f64,
    length: f64,
    max_pts: usize,
) -> Result<Flame1DResult, String> {
    KineticsGas::new(file, phase)?.burner_flame(t_burner, p, y_in, mdot_flux, length, max_pts)
}

/// Direct counterflow diffusion flame & extinction S-curve entrypoint.
pub fn run_counterflow_study(
    file: &str,
    phase: &str,
    p: f64,
    width: f64,
    t_fuel: f64,
    mdot_fuel_base: f64,
    y_fuel: &[f64],
    t_ox: f64,
    mdot_ox_base: f64,
    y_ox: &[f64],
    flux_scales: &[f64],
    max_pts: usize,
) -> Result<CounterflowSweepResult, String> {
    KineticsGas::new(file, phase)?.counterflow_extinction_sweep(
        p,
        width,
        t_fuel,
        mdot_fuel_base,
        y_fuel,
        t_ox,
        mdot_ox_base,
        y_ox,
        flux_scales,
        max_pts,
    )
}

/// Direct reflected-shock constant-volume shock-tube entrypoint.
pub fn run_shock_tube_study(
    file: &str,
    phase: &str,
    t5: f64,
    p5: f64,
    y: &[f64],
    t_end: f64,
    t_grid: &[f64],
) -> Result<ShockTubeResult, String> {
    KineticsGas::new(file, phase)?.shock_tube(t5, p5, y, t_end, t_grid)
}

/// One reaction row in [`ChemSensitivityCliReport`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ChemSensitivityCliRow {
    /// Zero-based reaction index in the mechanism.
    pub index: usize,
    /// Stoichiometric reaction equation string.
    pub equation: String,
    /// Normalized temperature sensitivity $S_{T,i} = (1/T)\,\partial T / \partial \ln A_i$ [-].
    pub sens_t: f64,
    /// Normalized target-species sensitivity $S_{Y,i} = (1/Y)\,\partial Y / \partial \ln A_i$ [-].
    pub sens_y: Option<f64>,
}

/// Structured output for `omp-cli chem-sensitivity`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ChemSensitivityCliReport {
    pub mechanism: String,
    pub phase: String,
    pub mode: String,
    pub t0_k: f64,
    pub p0_pa: f64,
    pub tau_ign_s: Option<f64>,
    pub t_eval_s: f64,
    pub target_species: Option<String>,
    pub n_reactions: usize,
    pub sum_sens_t: f64,
    pub sum_sens_y: Option<f64>,
    pub reactions: Vec<ChemSensitivityCliRow>,
}

/// CLI entrypoint for per-reaction CVODES kinetic sensitivities (`omp-cli chem-sensitivity`).
///
/// Usage:
/// `omp-cli chem-sensitivity <mech.yaml> [--phase <name>] [--fuel <F> --oxidizer <OX> --phi <1.0> | --x <mole> | --y <mass>] [--mode cp|cv] [--T <K>] [--p <Pa>] [--t-end <s> | --t-frac <0..1>] [--t-max <s>] [--species <SP>] [--top <N|all>] [--json]`
pub fn cli_sensitivity(args: &[String]) -> Result<String, String> {
    const USAGE: &str = "usage: omp-cli chem-sensitivity <mech.yaml> [--phase <name>] \
        [--fuel <F> --oxidizer <OX> --phi <1.0> | --x <mole> | --y <mass>] \
        [--mode cp|cv] [--T <K>] [--p <Pa>] [--t-end <s> | --t-frac <0..1>] \
        [--t-max <s>] [--species <SP>] [--top <N|all>] [--json]";
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(USAGE.to_string());
    }
    let flag =
        |name: &str| -> Option<String> { args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned() };
    let num_flag = |name: &str, default: f64| -> Result<f64, String> {
        match flag(name) {
            Some(s) => s.parse::<f64>().map_err(|_| format!("invalid number for {name}: '{s}'")),
            None => Ok(default),
        }
    };
    let mech_file = flag("--mech")
        .or_else(|| args.first().filter(|a| !a.starts_with("--")).cloned())
        .ok_or_else(|| USAGE.to_string())?;
    let phase = flag("--phase").unwrap_or_default();
    let mode_str = flag("--mode").unwrap_or_else(|| "cp".to_string());
    let mode = match mode_str.to_ascii_lowercase().as_str() {
        "cp" | "const-p" | "constant-pressure" => ReactorMode::ConstantPressure,
        "cv" | "const-v" | "constant-volume" => ReactorMode::ConstantVolume,
        other => return Err(format!("unknown --mode '{other}' (expected cp or cv)")),
    };
    let t0 = num_flag("--T", 1200.0)?;
    let p0 = num_flag("--p", 101_325.0)?;
    if !(t0 > 0.0) || !(p0 > 0.0) {
        return Err("--T and --p must be positive".to_string());
    }
    let t_max = num_flag("--t-max", 5e-3)?;
    let json_out = args.iter().any(|a| a == "--json");

    if !cantera::available() {
        return Err(format!("the Cantera library is not available: chem-sensitivity {NEEDS_CANTERA}"));
    }
    let mech = thermo::load(&mech_file, &phase)?;
    let y0 = if let Some(xspec) = flag("--x") {
        mech.y_of_x(&xspec)?
    } else if let Some(yspec) = flag("--y") {
        mech.y_of_y(&yspec)?
    } else {
        let fuel = flag("--fuel").unwrap_or_else(|| "H2".to_string());
        let oxidizer = flag("--oxidizer").unwrap_or_else(|| "O2:1, N2:3.76".to_string());
        let phi = num_flag("--phi", 1.0)?;
        if !(phi > 0.0) {
            return Err("--phi must be positive".to_string());
        }
        mech.fuel_air(&fuel, &oxidizer, phi)?
    };

    let kg = KineticsGas::new(&mech_file, &phase)?;
    let target_sp = match flag("--species") {
        Some(sp) if !sp.trim().is_empty() => {
            let idx = kg
                .species_index(sp.trim())
                .ok_or_else(|| format!("species '{}' is not in mechanism '{}'", sp.trim(), mech_file))?;
            Some(idx)
        }
        _ => None,
    };

    let (tau_ign, t_eval) = if let Some(te_str) = flag("--t-end") {
        let te: f64 = te_str.parse().map_err(|_| format!("invalid --t-end: '{te_str}'"))?;
        if !(te > 0.0) {
            return Err("--t-end must be positive".to_string());
        }
        (None, te)
    } else {
        let frac = num_flag("--t-frac", 0.88)?;
        if !(frac > 0.0) {
            return Err("--t-frac must be positive".to_string());
        }
        let gas = Gas::new(&mech_file, &phase)?;
        let cp_flag = mode == ReactorMode::ConstantPressure;
        let tau = gas
            .ignition_delay_mode(cp_flag, t0, p0, &y0, t_max, &crate::model::ChemSettings::default())?
            .ok_or_else(|| format!("mixture did not ignite within --t-max {t_max:.3e} s; pass --t-end explicitly"))?;
        (Some(tau), frac * tau)
    };

    let p_or_rho = match mode {
        ReactorMode::ConstantPressure => p0,
        ReactorMode::ConstantVolume => kg.props(t0, p0, &y0)?.rho,
    };
    let sens = kg.sensitivity(mode, t0, p_or_rho, &y0, t_eval, target_sp)?;
    let n_rxn = sens.sens_t.len();
    let sum_t: f64 = sens.sens_t.iter().sum();
    let sum_y = (!sens.sens_y.is_empty()).then(|| sens.sens_y.iter().sum());

    let mut order: Vec<usize> = (0..n_rxn).collect();
    let top_arg = flag("--top").unwrap_or_else(|| "all".to_string());
    if !top_arg.eq_ignore_ascii_case("all") {
        let k: usize =
            top_arg.parse().map_err(|_| format!("invalid --top value '{top_arg}' (expected integer or 'all')"))?;
        order.sort_by(|&a, &b| {
            sens.sens_t[b].abs().partial_cmp(&sens.sens_t[a].abs()).unwrap_or(std::cmp::Ordering::Equal)
        });
        order.truncate(k);
    }

    let reactions: Vec<ChemSensitivityCliRow> = order
        .into_iter()
        .map(|i| ChemSensitivityCliRow {
            index: i,
            equation: sens.equations.get(i).cloned().unwrap_or_else(|| format!("R{i}")),
            sens_t: sens.sens_t[i],
            sens_y: sens.sens_y.get(i).copied(),
        })
        .collect();

    let report = ChemSensitivityCliReport {
        mechanism: mech_file,
        phase,
        mode: if mode == ReactorMode::ConstantPressure { "cp".into() } else { "cv".into() },
        t0_k: t0,
        p0_pa: p0,
        tau_ign_s: tau_ign,
        t_eval_s: t_eval,
        target_species: sens.target_species_name.clone(),
        n_reactions: n_rxn,
        sum_sens_t: sum_t,
        sum_sens_y: sum_y,
        reactions,
    };

    if json_out {
        serde_json::to_string_pretty(&report).map_err(|e| format!("JSON serialization failed: {e}"))
    } else {
        let mut out = String::new();
        out.push_str(&format!(
            "chem-sensitivity: {} (mode={}, T0={:.2} K, p0={:.1} Pa, t_eval={:.6e} s{}, {} reactions)\n",
            report.mechanism,
            report.mode,
            report.t0_k,
            report.p0_pa,
            report.t_eval_s,
            report.tau_ign_s.map(|tau| format!(", tau_ign={tau:.6e} s")).unwrap_or_default(),
            report.n_reactions,
        ));
        if let Some(sp) = &report.target_species {
            out.push_str(&format!("{:>5}  {:>14}  {:>14}  equation\n", "idx", "S_T", format!("S_{sp}")));
            for r in &report.reactions {
                out.push_str(&format!(
                    "{:>5}  {:>+14.6e}  {:>+14.6e}  {}\n",
                    r.index,
                    r.sens_t,
                    r.sens_y.unwrap_or(0.0),
                    r.equation
                ));
            }
            out.push_str(&format!(
                "sum:   {:>+14.6e}  {:>+14.6e}  (all {} reactions)\n",
                report.sum_sens_t,
                report.sum_sens_y.unwrap_or(0.0),
                report.n_reactions,
            ));
        } else {
            out.push_str(&format!("{:>5}  {:>14}  equation\n", "idx", "S_T"));
            for r in &report.reactions {
                out.push_str(&format!("{:>5}  {:>+14.6e}  {}\n", r.index, r.sens_t, r.equation));
            }
            out.push_str(&format!("sum:   {:>+14.6e}  (all {} reactions)\n", report.sum_sens_t, report.n_reactions));
        }
        Ok(out)
    }
}

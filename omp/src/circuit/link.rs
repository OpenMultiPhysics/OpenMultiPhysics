//! Glue between the model map and the circuit engine: connectivity → circuit nodes, building the
//! netlist from the `el_*` components, model checks, the electro-mechanical co-simulation with
//! Chrono shafts, the AC sweep of the Steady State study and result metrics.

use super::control::{Afe, Controller, CtrlKind, Dab, DcDrive, Foc, Leg, Modulation, Vhz};
use super::defs::SQUARE_WAVE;
use super::devices::{self, DiodeSpec, LossSpec, SwitchKind, SwitchSpec, ThermalSpec};
use super::engine::{heat_of, Circuit, Elem, Gate, Ind, Kind, Meter, Options, Src, Sw};
use super::machines::{Dcm, Im, Mech, Pmsm};
use super::thermal::Heat;
use super::waveform::{Carrier, Waveform};
use crate::assemble::{Built, Ctx, Probe, P};
use crate::library::{self, Domain};
use crate::model::{FnSpec, Project, Study, Value};
use crate::validate::Issue;
use num_complex::Complex64;
use std::collections::HashMap;

/// Coupling of a machine to a Chrono shaft: the machine element, the shaft and the externally
/// driven torque item.
#[derive(Clone, Debug)]
pub struct MotorLink {
    pub elem: usize,
    pub shaft: i32,
    pub item: i32,
}

/// The circuit of a model with its Chrono coupling.
pub struct Runtime {
    pub circuit: Circuit,
    pub links: Vec<MotorLink>,
    /// impedance probes: (component, node p, node n)
    pub zprobes: Vec<(String, usize, usize)>,
    /// no Chrono components besides the circuit (a dummy shaft keeps the Chrono clock running)
    pub pure: bool,
}

impl Runtime {
    pub fn summary(&self) -> String {
        let s = &self.circuit.stats;
        format!(
            "circuit: {} nodes, {} elements, {} ({}) with sub-step {} s, {} solver steps ({} repeated), {} iterations, {} switching events{}",
            self.circuit.n_nodes,
            self.circuit.elems.len(),
            self.circuit.opts.method.name(),
            if self.circuit.opts.adaptive { "adaptive" } else { "fixed step" },
            crate::model::fmt_num(self.circuit.h_sub),
            s.steps,
            s.rejected,
            s.iterations,
            s.events,
            if s.unconverged > 0 { format!(", {} steps without full convergence of the switch states", s.unconverged) } else { String::new() }
        )
    }

    /// Scalar results: losses and temperatures of power devices, meter averages.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let t = self.circuit.t.max(1e-12);
        for e in &self.circuit.elems {
            let name = if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
            match &e.kind {
                Kind::Sw(s) if s.spec.kind != SwitchKind::Ideal => {
                    out.push((name.clone(), "average conduction loss".into(), s.e_cond / t, "W".into()));
                    out.push((name.clone(), "average switching loss".into(), (s.e_on + s.e_off + s.e_rr) / t, "W".into()));
                    out.push((name, "peak junction temperature".into(), s.tj_max, "°C".into()));
                }
                Kind::Ammeter(m) => {
                    out.push((name.clone(), "average power".into(), m.e / t, "W".into()));
                    out.push((name, "RMS current".into(), (m.acc2 / t).sqrt(), "A".into()));
                }
                Kind::Voltmeter(m) => out.push((name, "RMS voltage".into(), (m.acc2 / t).sqrt(), "V".into())),
                _ => {}
            }
            if let Some(h) = heat_of(&e.kind) {
                let name = if e.tag.is_empty() { e.comp.clone() } else { format!("{} {}", e.comp, e.tag) };
                out.push((name.clone(), "average heat dissipation".into(), h.e / t, "W".into()));
                out.push((name, "peak temperature".into(), h.t_max, "°C".into()));
            }
        }
    }
}

/// Whether the heat port of a component is wired to a thermal network or an FE part.
pub fn heat_wired(project: &Project, comp: u32) -> bool {
    project.connections.iter().any(|x| (x.a.comp == comp && x.a.port == "heat") || (x.b.comp == comp && x.b.port == "heat"))
}

/// Thermal node of an electrically heated component from its Thermal attributes (None: model off).
/// With the heat port wired the temperature comes from the thermal network (the losses go there):
/// the node then only collects the losses, and without the self-heating model its resistance
/// does not follow the temperature.
fn heat_of_params(p: &P) -> Result<Option<Heat>, String> {
    if heat_wired(p.project, p.comp.id) {
        let mut h = if p.boolean("thermal") { Heat::new(p.num("c_th")?.max(0.0), 1.0, p.num("alpha_r")?, p.num("t_ref")?, p.num("dt0")?) } else { Heat::new(0.0, 1.0, 0.0, 25.0, 0.0) };
        h.ext = true;
        return Ok(Some(h));
    }
    if !p.boolean("thermal") {
        return Ok(None);
    }
    let (c, rth) = (p.num("c_th")?, p.num("r_th")?);
    if c < 0.0 || rth <= 0.0 {
        return Err(format!("{}: the heat capacity must not be negative and the thermal resistance must be positive", p.comp.name));
    }
    Ok(Some(Heat::new(c, rth, p.num("alpha_r")?, p.num("t_ref")?, p.num("dt0")?)))
}

fn mech_of(kind: &mut Kind) -> Option<&mut Mech> {
    match kind {
        Kind::Pmsm(m) => Some(&mut m.mech),
        Kind::Im(m) => Some(&mut m.mech),
        Kind::Dcm(m) => Some(&mut m.mech),
        _ => None,
    }
}

impl Built {
    /// One step of all physics: the circuit over the step (with the shaft speeds of the motors
    /// read back from Chrono), the resulting motor torques applied to the shafts, then Chrono.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let t0 = self.sim.time();
        if let Some(rt) = self.circuit.as_mut() {
            let t0 = rt.circuit.t;
            for l in &rt.links {
                let s = self.sim.shaft_get(l.shaft);
                if let Some(m) = mech_of(&mut rt.circuit.elems[l.elem].kind) {
                    m.ext_w0 = s[1];
                    m.ext_acc = s[2];
                    m.ext_t0 = t0;
                    m.t_int = 0.0;
                }
            }
            rt.circuit.advance(dt)?;
            for l in &rt.links {
                if let Some(m) = mech_of(&mut rt.circuit.elems[l.elem].kind) {
                    self.sim.shaft_torque_set(l.item, m.t_int / dt);
                }
            }
        }
        self.gas_step(dt)?;
        if let Some(th) = self.thermal.as_mut() {
            th.before(&mut self.sim, self.circuit.as_mut().map(|r| &mut r.circuit), t0, dt);
        }
        self.sim.step(dt)?;
        if let Some(th) = self.thermal.as_mut() {
            th.after(&mut self.sim, self.circuit.as_mut().map(|r| &mut r.circuit), t0 + dt, dt)?;
        }
        Ok(())
    }

    /// Static study: DC operating point of the circuit, then the static equilibrium of the Chrono system.
    pub fn do_static(&mut self, nonlinear: bool) -> Result<(), String> {
        if let Some(th) = self.thermal.as_mut() {
            th.steady()?;
        }
        if let Some(rt) = self.circuit.as_mut() {
            rt.circuit.dc_op()?;
            if rt.pure {
                return Ok(());
            }
        }
        if self.thermal.as_ref().is_some_and(|t| t.pure) {
            return Ok(());
        }
        self.sim.do_static(nonlinear)
    }
}

// ----------------------------------------------------------------------------------- connectivity

/// Electrical nodes and signal nets of the model.
pub struct Nets {
    /// circuit node of every electrical pin (0 = ground)
    pub node: HashMap<(u32, String), usize>,
    pub n_nodes: usize,
    /// members of every signal net (by net index) and the net of every signal port
    pub sig_of: HashMap<(u32, String), usize>,
    pub sig_members: Vec<Vec<(u32, String)>>,
    /// number of pins on each electrical node
    pub pins: HashMap<usize, usize>,
}

fn find(p: &mut [usize], i: usize) -> usize {
    let mut r = i;
    while p[r] != r {
        r = p[r];
    }
    let mut j = i;
    while p[j] != r {
        let n = p[j];
        p[j] = r;
        j = n;
    }
    r
}

impl Nets {
    pub fn new(project: &Project) -> Nets {
        let mut keys: Vec<(u32, String, Domain)> = vec![];
        for c in project.components.iter().filter(|c| super::is_circuit(&c.kind)) {
            for pt in library::ports_of(c) {
                if matches!(pt.domain, Domain::Electric | Domain::Signal) {
                    keys.push((c.id, pt.name.clone(), pt.domain));
                }
            }
        }
        let idx: HashMap<(u32, String), usize> = keys.iter().enumerate().map(|(i, k)| ((k.0, k.1.clone()), i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        for con in &project.connections {
            if let (Some(&a), Some(&b)) = (idx.get(&(con.a.comp, con.a.port.clone())), idx.get(&(con.b.comp, con.b.port.clone())))
                && keys[a].2 == keys[b].2 {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    parent[ra] = rb;
                }
        }
        // ground group
        let mut ground_roots = vec![];
        for (i, k) in keys.iter().enumerate() {
            if k.2 == Domain::Electric && project.comp(k.0).map(|c| c.kind == "el_ground").unwrap_or(false) {
                ground_roots.push(find(&mut parent, i));
            }
        }
        let mut node_of_root: HashMap<usize, usize> = HashMap::new();
        for r in &ground_roots {
            node_of_root.insert(*r, 0);
        }
        let mut next = 1;
        let mut node = HashMap::new();
        let mut pins: HashMap<usize, usize> = HashMap::new();
        let mut sig_root: HashMap<usize, usize> = HashMap::new();
        let mut sig_of = HashMap::new();
        let mut sig_members: Vec<Vec<(u32, String)>> = vec![];
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            match k.2 {
                Domain::Electric => {
                    let n = *node_of_root.entry(r).or_insert_with(|| {
                        next += 1;
                        next - 1
                    });
                    node.insert((k.0, k.1.clone()), n);
                    *pins.entry(n).or_default() += 1;
                }
                _ => {
                    let s = *sig_root.entry(r).or_insert_with(|| {
                        sig_members.push(vec![]);
                        sig_members.len() - 1
                    });
                    sig_members[s].push((k.0, k.1.clone()));
                    sig_of.insert((k.0, k.1.clone()), s);
                }
            }
        }
        Nets { node, n_nodes: next, sig_of, sig_members, pins }
    }

    pub fn n(&self, comp: u32, pin: &str) -> usize {
        self.node.get(&(comp, pin.to_string())).copied().unwrap_or(0)
    }

    /// Other ports on the signal net of a port.
    pub fn partners(&self, comp: u32, port: &str) -> Vec<(u32, String)> {
        match self.sig_of.get(&(comp, port.to_string())) {
            Some(s) => self.sig_members[*s].iter().filter(|m| !(m.0 == comp && m.1 == port)).cloned().collect(),
            None => vec![],
        }
    }
}

// ----------------------------------------------------------------------------------- parameters

fn pmsm_preset(name: &str) -> Option<(i64, f64, f64, f64, f64)> {
    Some(match name {
        "2.2 kW / 400 V interior-magnet (generic)" => (3, 3.6, 0.036, 0.051, 0.545),
        "0.75 kW / 48 V surface-magnet (generic)" => (4, 0.08, 3e-4, 3e-4, 0.02),
        _ => return None,
    })
}

fn im_preset(name: &str) -> Option<(i64, f64, f64, f64, f64)> {
    Some(match name {
        "2.2 kW / 400 V / 50 Hz (generic)" => (2, 3.7, 2.1, 0.021, 0.224),
        "0.37 kW / 230 V / 50 Hz (generic)" => (2, 17.0, 10.0, 0.09, 0.7),
        _ => return None,
    })
}

fn dcm_preset(name: &str) -> Option<(f64, f64, f64)> {
    Some(match name {
        "24 V / 100 W permanent magnet (generic)" => (0.5, 1.5e-3, 0.06),
        "12 V / 20 W permanent magnet (generic)" => (1.2, 1e-3, 0.03),
        _ => return None,
    })
}

fn waveform(p: &P) -> Result<Waveform, String> {
    Ok(match p.choice("wave").as_str() {
        "Sine" => Waveform::Sine { amp: p.num("amp")?, freq: p.num("freq")?, phase_deg: p.num("phase")?, offset: p.num("offset")?, delay: p.num("delay")?, damping: p.num("damping")? },
        "Pulse" => Waveform::Pulse { v1: p.num("v1")?, v2: p.num("v2")?, delay: p.num("delay")?, rise: p.num("rise")?, fall: p.num("fall")?, width: p.num("width")?, period: p.num("period")? },
        "Function" => Waveform::Func(p.func("fn")),
        _ => Waveform::Dc(p.num("dc")?),
    })
}

fn table_points(f: &FnSpec) -> Vec<[f64; 2]> {
    match f {
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.clone(),
        _ => vec![],
    }
}

/// Switch data of a semiconductor component (preset or datasheet-style parameters).
fn semi_spec(p: &P, kind: &str) -> Result<SwitchSpec, String> {
    let preset = p.choice("preset");
    let mut spec = if preset != "Custom" && (kind != "el_diode" || preset != "Custom") {
        devices::preset(&preset).or_else(|| devices::diode_preset(&preset)).ok_or_else(|| format!("{}: unknown device data '{preset}'", p.comp.name))?
    } else {
        let loss = LossSpec { e_on: p.num("eon")? * 1e-3, e_off: p.num("eoff")? * 1e-3, e_rr: p.num("err")? * 1e-3, i_ref: p.num("i_ref")?, v_ref: p.num("v_ref")?, ke: p.num("ke")?, kv: p.num("kv")?, tc_e: p.num("tc_e")?, t_ref: 25.0 };
        let thermal = ThermalSpec { r_jc: p.num("rth_jc")?, tau1: p.num("tau1")?, tau2: p.num("tau2")?, frac1: 0.6, r_ca: 0.0, feedback: true };
        let diode = |tc_vf: f64| DiodeSpec { vf: p.num("vf").unwrap_or(0.7), rd: p.num("rd").unwrap_or(0.01), tc_vf, tc_rd: 0.003 };
        match kind {
            "el_mosfet" => SwitchSpec { kind: SwitchKind::Mosfet, v_th: p.num("vth")?, r_on: p.num("rds_on")?, tc_r: p.num("tc_r")?, diode: Some(diode(-2e-3)), loss, thermal, ..SwitchSpec::ideal() },
            "el_igbt" => SwitchSpec { kind: SwitchKind::Igbt, v_th: p.num("vth")?, v_ce0: p.num("vce0")?, r_ce: p.num("rce")?, tc_vce: p.num("tc_vce")?, tc_r: 0.004, diode: Some(diode(-1.5e-3)), loss, thermal, ..SwitchSpec::ideal() },
            _ => SwitchSpec { kind: SwitchKind::Diode, diode: Some(diode(p.num("tc_vf")?)), loss: LossSpec { e_on: 0.0, e_off: 0.0, ..loss }, thermal, ..SwitchSpec::ideal() },
        }
    };
    if p.boolean("use_curve") {
        let (v0, r) = devices::linearize(&table_points(&p.func("curve")));
        match spec.kind {
            SwitchKind::Mosfet => spec.r_on = r.max(1e-6),
            SwitchKind::Igbt => {
                spec.v_ce0 = v0;
                spec.r_ce = r;
            }
            SwitchKind::Diode => spec.diode = Some(DiodeSpec { vf: v0, rd: r, ..spec.diode.unwrap_or(DiodeSpec { vf: 0.7, rd: 0.01, tc_vf: 0.0, tc_rd: 0.0 }) }),
            SwitchKind::Ideal => {}
        }
    }
    if !p.boolean("thermal") {
        spec.thermal = ThermalSpec::NONE;
    } else {
        spec.thermal.r_ca = p.num("r_ca")?;
    }
    Ok(spec)
}

/// Switch data of the devices of a converter component.
fn leg_spec(p: &P) -> Result<SwitchSpec, String> {
    let mut spec = match p.choice("device").as_str() {
        "IGBT" => devices::preset(&p.choice("igbt")).or_else(|| devices::preset("Generic 600 V / 50 A IGBT")),
        "Ideal switch" => {
            let mut s = SwitchSpec::ideal();
            s.r_on = p.num("r_on")?;
            Some(s)
        }
        _ => devices::preset(&p.choice("mosfet")).or_else(|| devices::preset("Generic 650 V / 30 A Si MOSFET")),
    }
    .ok_or("unknown device data")?;
    if spec.kind != SwitchKind::Ideal {
        if !p.boolean("thermal") {
            spec.thermal = ThermalSpec::NONE;
        } else {
            spec.thermal.r_ca = p.num("r_ca")?;
        }
    }
    Ok(spec)
}

fn mech_of_params(p: &P, ext_default: bool) -> Result<Mech, String> {
    let _ = ext_default;
    Ok(Mech::new(p.num("j")?, p.num("b")?, p.func("load"), p.num("load_quad")?, p.num("w0")?, 0.0))
}

struct ConvInfo {
    legs: Vec<usize>,
    dcp: usize,
    dcn: usize,
    fsw: f64,
    vdc_nom: f64,
    modulation: Modulation,
    taken: bool,
    /// (high-side, low-side) element of every leg ([`usize::MAX`] low-side: averaged leg)
    leg_elems: Vec<[usize; 2]>,
}

/// Builds the circuit of the model's `el_*` components; None without any.
pub(crate) fn build(cx: &mut Ctx, project: &Project, case: usize, shaft_ports: &HashMap<(u32, String), i32>) -> Result<Option<Runtime>, String> {
    let comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| super::is_circuit(&c.kind)).collect();
    if comps.is_empty() {
        return Ok(None);
    }
    let nets = Nets::new(project);
    let pure = project.components.iter().all(|c| super::is_circuit(&c.kind) || crate::thermal_net::is_thermal(&c.kind));
    let cs = &project.study.circuit;
    let opts = Options {
        method: cs.method,
        adaptive: cs.adaptive,
        lte_reltol: cs.lte_reltol.max(1e-12),
        lte_abstol: cs.lte_abstol.max(1e-18),
        h_min: cs.min_step.max(0.0),
        h_max: cs.max_step.max(0.0),
        locate_events: cs.locate_events,
        max_iter: (cs.max_iter.max(5)),
        reltol: cs.reltol,
        abstol: cs.abstol,
        dc_init: cs.dc_init,
        t_amb: cs.t_amb,
        step: cs.step.max(0.0),
        sw_points: cs.sw_points,
    };
    let mut elems: Vec<Elem> = vec![];
    let mut legs: Vec<Leg> = vec![];
    let mut conv: HashMap<u32, ConvInfo> = HashMap::new();
    let mut motor: HashMap<u32, usize> = HashMap::new();
    let mut links_wanted: Vec<(usize, u32)> = vec![];
    let mut zprobes = vec![];
    let t_amb = opts.t_amb;

    macro_rules! push {
        ($comp:expr, $tag:expr, $kind:expr) => {{
            elems.push(Elem::new(&$comp.name, $tag, $kind));
            let i = elems.len() - 1;
            i
        }};
    }

    // ------------------------------------------------------------------ pass 1: devices, converters, machines
    for c in &comps {
        let p = P { comp: c, project, case };
        let n = |pin: &str| nets.n(c.id, pin);
        let name = c.name.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        (|| -> Result<(), String> {
            match c.kind.as_str() {
                "el_ground" => {}
                "el_resistor" => {
                    let r = p.num("r")?;
                    push!(c, "", Kind::R { a: n("p"), b: n("n"), r, r0: r, heat: heat_of_params(&p)? });
                }
                "el_capacitor" => {
                    let ic = p.num("ic")?;
                    push!(c, "", Kind::C { a: n("p"), b: n("n"), c: p.num("c")?, ic, v0: ic, vm: ic, i0: 0.0, i: 0.0 });
                }
                "el_inductor" => {
                    let l = p.num("l")?;
                    let ic = p.num("ic")?;
                    push!(c, "", Kind::Ind(Ind { p: [n("p"), 0], n: [n("n"), 0], nw: 1, l: [[l, 0.0], [0.0, 0.0]], r: [p.num("r")?, 0.0], ic: [ic, 0.0], i0: [ic, 0.0], im: [ic, 0.0], vl0: [0.0; 2], r0: [p.num("r")?, 0.0], heat: heat_of_params(&p)? }));
                }
                "el_coupled_inductors" | "el_transformer" => {
                    let (l1, l2, k) = if c.kind == "el_transformer" {
                        let (l1, ratio) = (p.num("l1")?, p.num("ratio")?);
                        if ratio == 0.0 {
                            return Err("the turns ratio must not be zero".into());
                        }
                        (l1, l1 / (ratio * ratio), p.num("k")?)
                    } else {
                        (p.num("l1")?, p.num("l2")?, p.num("k")?)
                    };
                    let m = k * (l1 * l2).sqrt();
                    push!(c, "", Kind::Ind(Ind { p: [n("p1"), n("p2")], n: [n("n1"), n("n2")], nw: 2, l: [[l1, m], [m, l2]], r: [p.num("r1")?, p.num("r2")?], ic: [0.0; 2], i0: [0.0; 2], im: [0.0; 2], vl0: [0.0; 2], r0: [p.num("r1")?, p.num("r2")?], heat: None }));
                }
                "el_ideal_transformer" => {
                    push!(c, "", Kind::Xfmr { p1: n("p1"), n1: n("n1"), p2: n("p2"), n2: n("n2"), ratio: p.num("ratio")? });
                }
                "el_vsource" | "el_isource" => {
                    let wave = waveform(&p)?;
                    let src = Src { p: n("p"), n: n("n"), last: wave.eval(0.0), wave, ac_mag: p.num("ac_mag")?, ac_phase: p.num("ac_phase")? };
                    push!(c, "", if c.kind == "el_vsource" { Kind::V(src) } else { Kind::I(src) });
                }
                "el_pwm" => {
                    let wave = Waveform::Pwm { lo: p.num("lo")?, hi: p.num("hi")?, fsw: p.num("fsw")?, duty: p.func("duty"), carrier: Carrier::from_name(&p.choice("carrier")), phase: p.num("phase")? };
                    let src = Src { p: n("p"), n: n("n"), last: wave.eval(0.0), wave, ac_mag: p.num("ac_mag")?, ac_phase: 0.0 };
                    push!(c, "", Kind::V(src));
                }
                "el_vcvs" => {
                    push!(c, "", Kind::Vcvs { p: n("p"), n: n("n"), cp: n("cp"), cn: n("cn"), mu: p.num("mu")? });
                }
                "el_vccs" => {
                    push!(c, "", Kind::Vccs { p: n("p"), n: n("n"), cp: n("cp"), cn: n("cn"), gm: p.num("gm")? });
                }
                "el_ccvs" => {
                    push!(c, "", Kind::Ccvs { p: n("p"), n: n("n"), sp: n("cp"), sn: n("cn"), rm: p.num("rm")? });
                }
                "el_cccs" => {
                    push!(c, "", Kind::Cccs { p: n("p"), n: n("n"), sp: n("cp"), sn: n("cn"), beta: p.num("beta")? });
                }
                "el_diode" => {
                    if p.choice("mode").starts_with("Shockley") {
                        push!(c, "", Kind::Diode { a: n("p"), k: n("n"), is: p.num("is")?, nvt: p.num("n")? * 0.025852, vd: 0.0, id: 0.0 });
                    } else {
                        let spec = semi_spec(&p, "el_diode")?;
                        let mut sw = Sw::new(n("n"), n("p"), Gate::Off, spec, t_amb);
                        sw.ext_case = heat_wired(project, c.id);
                        push!(c, "", Kind::Sw(sw));
                    }
                }
                "el_switch" => {
                    let mut spec = SwitchSpec::ideal();
                    spec.r_on = p.num("r_on")?;
                    spec.g_off = p.num("g_off")?;
                    spec.v_th = p.num("vth")?;
                    if p.boolean("diode") {
                        spec.diode = Some(DiodeSpec { vf: p.num("vf")?, rd: p.num("rd")?, tc_vf: 0.0, tc_rd: 0.0 });
                    }
                    push!(c, "", Kind::Sw(Sw::new(n("d"), n("s"), Gate::Pin { g: n("g"), th: spec.v_th }, spec, t_amb)));
                }
                "el_mosfet" | "el_igbt" => {
                    let spec = semi_spec(&p, &c.kind)?;
                    let (d, s) = if c.kind == "el_mosfet" { (n("d"), n("s")) } else { (n("c"), n("e")) };
                    let mut sw = Sw::new(d, s, Gate::Pin { g: n("g"), th: spec.v_th }, spec, t_amb);
                    sw.ext_case = heat_wired(project, c.id);
                    push!(c, "", Kind::Sw(sw));
                }
                "el_half_bridge" | "el_hbridge" | "el_inverter3" => {
                    let averaged = p.choice("model").starts_with("Averaged");
                    let fsw = p.num("fsw")?;
                    if fsw <= 0.0 {
                        return Err("the switching frequency must be positive".into());
                    }
                    // square-wave (phase-shift) operation of a full bridge: open loop or driven by a dual-active-bridge controller
                    let dab_wired = nets.partners(c.id, "cmd").iter().any(|(id, _)| project.comp(*id).map(|x| x.kind == "el_dab_ctrl").unwrap_or(false));
                    let square = c.kind == "el_hbridge" && !averaged && (dab_wired || p.choice("ctrl") == SQUARE_WAVE);
                    let carrier = if square { Carrier::SawUp } else { Carrier::from_name(&p.choice("carrier")) };
                    let dead = if averaged { 0.0 } else { p.num("dead")? };
                    let spec = if averaged { SwitchSpec::ideal() } else { leg_spec(&p)? };
                    let (outs, tags): (Vec<usize>, Vec<&str>) = match c.kind.as_str() {
                        "el_half_bridge" => (vec![n("out")], vec!["leg"]),
                        "el_hbridge" => (vec![n("a"), n("b")], vec!["leg A", "leg B"]),
                        _ => (vec![n("a"), n("b"), n("c")], vec!["leg A", "leg B", "leg C"]),
                    };
                    let (dcp, dcn) = (n("dcp"), n("dcn"));
                    let mut leg_ids = vec![];
                    let mut sw_idx = vec![];
                    let mut leg_elems: Vec<[usize; 2]> = vec![];
                    // open-loop duty ratios
                    let controlled = !nets.partners(c.id, "cmd").is_empty();
                    for (k, (out, tag)) in outs.iter().zip(&tags).enumerate() {
                        let mut leg = Leg::new(fsw, carrier, 0.0, dead, 0.5, None);
                        match c.kind.as_str() {
                            "el_half_bridge" => leg.duty_fn = Some(p.func("duty")),
                            "el_hbridge" if square => {
                                // 50 % duty, the legs in anti-phase: ±V_dc square wave, shifted by the phase-shift function / controller
                                leg.phase_off = 0.5 * k as f64;
                                leg.phase = leg.phase_off;
                                leg.phase_cmd = leg.phase_off;
                                if !dab_wired {
                                    leg.phase_fn = Some(p.func("shift"));
                                }
                            }
                            "el_hbridge" if !controlled => {
                                if k == 0 {
                                    leg.duty_fn = if p.choice("ctrl") == "Zero" { Some(FnSpec::Const { v: 0.5 }) } else { Some(p.func("duty")) };
                                } else {
                                    leg.mirror = Some(legs.len() - 1);
                                }
                            }
                            "el_inverter3" if !controlled => {
                                let (m, f) = (p.num("m")?, p.num("f_out")?);
                                leg.duty_fn = Some(FnSpec::Sine { amp: 0.5 * m, freq: f, phase: -(k as f64) * std::f64::consts::TAU / 3.0, offset: 0.5 });
                            }
                            _ => {}
                        }
                        legs.push(leg);
                        let li = legs.len() - 1;
                        leg_ids.push(li);
                        if averaged {
                            let ai = push!(c, tag, Kind::AvgLeg { dcp, dcn, out: *out, leg: li, duty: 0.5 });
                            leg_elems.push([ai, usize::MAX]);
                        } else {
                            let hi = push!(c, &format!("{tag} high-side"), Kind::Sw(Sw::new(dcp, *out, Gate::Driven(2 * li), spec, t_amb)));
                            let lo = push!(c, &format!("{tag} low-side"), Kind::Sw(Sw::new(*out, dcn, Gate::Driven(2 * li + 1), spec, t_amb)));
                            elems[hi].detail = false;
                            elems[lo].detail = false;
                            sw_idx.push(hi);
                            sw_idx.push(lo);
                            leg_elems.push([hi, lo]);
                        }
                    }
                    if !averaged && spec.kind != SwitchKind::Ideal {
                        push!(c, "total", Kind::LossSum { idx: sw_idx });
                    }
                    conv.insert(c.id, ConvInfo { legs: leg_ids, dcp, dcn, fsw, vdc_nom: p.num("vdc_nom").unwrap_or(48.0), modulation: if c.kind == "el_inverter3" { Modulation::from_name(&p.choice("modulation")) } else { Modulation::Svpwm }, taken: false, leg_elems });
                }
                "el_pmsm" | "el_induction" | "el_dc_motor" => {
                    let mech = mech_of_params(&p, false)?;
                    let kind = match c.kind.as_str() {
                        "el_pmsm" => {
                            let preset = p.choice("preset");
                            let (pp, rs, ld, lq, psif) = match pmsm_preset(&preset) {
                                Some(v) => v,
                                None => (p.int("pp")? as i64, p.num("rs")?, p.num("ld")?, p.num("lq")?, p.num("psif")?),
                            };
                            Kind::Pmsm(Pmsm::new([n("a"), n("b"), n("c")], pp as f64, rs, ld, lq, psif, mech, p.num("th0")?.to_radians()))
                        }
                        "el_induction" => {
                            let preset = p.choice("preset");
                            let (pp, rs, rr, lsgm, lm) = match im_preset(&preset) {
                                Some(v) => v,
                                None => (p.int("pp")? as i64, p.num("rs")?, p.num("rr")?, p.num("lsgm")?, p.num("lm")?),
                            };
                            Kind::Im(Im::new([n("a"), n("b"), n("c")], pp as f64, rs, rr, lsgm, lm, mech))
                        }
                        _ => {
                            let preset = p.choice("preset");
                            let (ra, la, k) = match dcm_preset(&preset) {
                                Some(v) => v,
                                None => (p.num("ra")?, p.num("la")?, p.num("k")?),
                            };
                            Kind::Dcm(Dcm::new(n("p"), n("n"), ra, la, k, mech))
                        }
                    };
                    let mut kind = kind;
                    let heat = heat_of_params(&p)?;
                    match &mut kind {
                        Kind::Pmsm(m) => m.heat = heat,
                        Kind::Im(m) => m.heat = heat,
                        Kind::Dcm(m) => m.heat = heat,
                        _ => {}
                    }
                    let i = push!(c, "", kind);
                    motor.insert(c.id, i);
                    let connected = project.connections.iter().any(|x| (x.a.comp == c.id && x.a.port == "shaft") || (x.b.comp == c.id && x.b.port == "shaft"));
                    if connected {
                        links_wanted.push((i, c.id));
                    }
                }
                "el_voltmeter" => {
                    let nn = if nets.pins.get(&n("n")).copied().unwrap_or(0) <= 1 && n("n") != 0 { 0 } else { n("n") };
                    push!(c, "", Kind::Voltmeter(Meter { p: n("p"), n: nn, acc: 0.0, acc2: 0.0, e: 0.0, val: 0.0, pw: 0.0 }));
                }
                "el_ammeter" => {
                    push!(c, "", Kind::Ammeter(Meter { p: n("p"), n: n("n"), acc: 0.0, acc2: 0.0, e: 0.0, val: 0.0, pw: 0.0 }));
                }
                "el_zprobe" => {
                    let i = push!(c, "", Kind::Zprobe { p: n("p"), n: n("n") });
                    elems[i].emit = false;
                    zprobes.push((c.name.clone(), n("p"), n("n")));
                }
                "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl" => {}
                other => return Err(format!("unknown circuit component '{other}'")),
            }
            Ok(())
        })()
        .map_err(ctx)?;
    }

    // ------------------------------------------------------------------ pass 2: controllers
    let mut ctrls: Vec<Controller> = vec![];
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_foc" | "el_vhz" | "el_dc_ctrl")) {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let want_conv = if c.kind == "el_dc_ctrl" { "el_hbridge" } else { "el_inverter3" };
        let want_motor = match c.kind.as_str() {
            "el_foc" => "el_pmsm",
            "el_dc_ctrl" => "el_dc_motor",
            _ => "el_induction",
        };
        let cv_id = nets.partners(c.id, "cmd").into_iter().find(|(id, pt)| pt == "cmd" && project.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false)).map(|x| x.0);
        let Some(cv_id) = cv_id else { return Err(format!("{name}: wire the cmd port to a {} ('cmd' port)", if want_conv == "el_hbridge" { "H-Bridge" } else { "Three-Phase Inverter" })) };
        let m_id = nets.partners(c.id, "meas").into_iter().find(|(_, pt)| pt == "sense").and_then(|(id, _)| project.comp(id).filter(|x| x.kind == want_motor).map(|x| x.id));
        if m_id.is_none() && c.kind != "el_vhz" {
            return Err(format!("{name}: wire the meas port to the sense port of a {}", if want_motor == "el_pmsm" { "PMSM" } else { "DC Motor" }));
        }
        let ci = conv.get_mut(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
        if ci.taken {
            return Err(format!("{name}: the converter already has a controller"));
        }
        ci.taken = true;
        for l in &ci.legs {
            legs[*l].duty_fn = None;
            legs[*l].mirror = None;
            legs[*l].duty = 0.5;
        }
        let mi = m_id.and_then(|id| motor.get(&id).copied());
        let mut ts = p.num("ts")?;
        if ts <= 0.0 {
            ts = if ci.fsw > 0.0 { 1.0 / ci.fsw } else { 1e-4 };
        }
        let rpm = std::f64::consts::PI / 30.0;
        let kind = match c.kind.as_str() {
            "el_foc" => {
                let Some(Kind::Pmsm(m)) = mi.map(|i| &elems[i].kind) else { return Err(format!("{name}: no PMSM")) };
                let torque_mode = p.choice("mode") == "Torque";
                let j_est = p.num("j_est")?;
                let mut f = Foc::new(
                    m.pp,
                    m.rs,
                    m.ld,
                    m.lq,
                    m.psif,
                    if j_est > 0.0 { j_est } else { m.mech.j },
                    std::f64::consts::TAU * p.num("alpha_c")?,
                    std::f64::consts::TAU * p.num("alpha_s")?,
                    p.num("i_max")?,
                    p.boolean("mtpa"),
                    p.boolean("fw"),
                    p.num("k_u")?,
                    torque_mode,
                    p.func("ref"),
                    p.num("id_ref")?,
                    ci.vdc_nom,
                );
                f.ref_scale = if torque_mode { 1.0 } else { rpm };
                CtrlKind::Foc(f)
            }
            "el_vhz" => CtrlKind::Vhz(Vhz::new(p.num("v_rated")?, p.num("f_rated")?, p.num("v_boost")?, p.func("f_ref"), p.num("ramp")?, ci.vdc_nom)),
            _ => {
                let Some(Kind::Dcm(m)) = mi.map(|i| &elems[i].kind) else { return Err(format!("{name}: no DC motor")) };
                let j_est = p.num("j_est")?;
                let mut d = DcDrive::new(m.ra, m.la, m.k, if j_est > 0.0 { j_est } else { m.mech.j }, std::f64::consts::TAU * p.num("alpha_c")?, std::f64::consts::TAU * p.num("alpha_s")?, p.num("i_max")?, p.func("ref"), 48.0);
                d.ref_scale = rpm;
                CtrlKind::Dc(d)
            }
        };
        ctrls.push(Controller { comp: name, kind, ts, next_t: 0.0, legs: ci.legs.clone(), machine: mi, dc: (ci.dcp, ci.dcn), modulation: ci.modulation, sense: None, aux: (0, 0), leg_elems: vec![] });
    }

    // ------------------------------------------------------------------ pass 3: grid-converter and DAB controllers
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_afe_ctrl" | "el_dab_ctrl")) {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let want_conv = if c.kind == "el_afe_ctrl" { "el_inverter3" } else { "el_hbridge" };
        let find_conv = |port: &str| nets.partners(c.id, port).into_iter().find(|(id, pt)| pt == "cmd" && project.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false)).map(|x| x.0);
        let Some(cv_id) = find_conv("cmd") else { return Err(format!("{name}: wire the cmd port to the cmd port of a {}", if want_conv == "el_hbridge" { "H-Bridge (secondary bridge)" } else { "Three-Phase Inverter" })) };
        let ci = conv.get_mut(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
        if ci.taken {
            return Err(format!("{name}: the converter already has a controller"));
        }
        ci.taken = true;
        if ci.leg_elems.iter().any(|e| e[1] == usize::MAX) {
            return Err(format!("{name}: the converter must use the switching model (the gating is derived from the carrier)"));
        }
        let mut ts = p.num("ts")?;
        if ts <= 0.0 {
            ts = if ci.fsw > 0.0 { 1.0 / ci.fsw } else { 1e-4 };
        }
        let tau = std::f64::consts::TAU;
        let (kind, sense, aux) = if c.kind == "el_afe_ctrl" {
            for l in &ci.legs {
                legs[*l].duty_fn = None;
                legs[*l].mirror = None;
                legs[*l].duty = 0.5;
            }
            let afe = Afe::new(p.num("l")?, p.num("r")?, p.num("c_dc")?, tau * p.num("alpha_c")?, tau * p.num("alpha_v")?, p.num("i_max")?, p.func("ref"), p.num("iq_ref")?, p.num("f_grid")?, p.num("pll_bw")?, p.num("k_u")?, ci.vdc_nom);
            (CtrlKind::Afe(afe), Some([nets.n(c.id, "a"), nets.n(c.id, "b"), nets.n(c.id, "c"), nets.n(c.id, "n")]), (0, 0))
        } else {
            let pri = nets.partners(c.id, "pri").into_iter().find(|(id, pt)| pt == "cmd" && project.comp(*id).map(|x| x.kind == "el_hbridge").unwrap_or(false)).map(|x| x.0);
            let Some(pri) = pri else { return Err(format!("{name}: wire the pri port to the cmd port of the primary H-Bridge")) };
            let pi = conv.get(&pri).ok_or_else(|| format!("{name}: the primary bridge is not part of the circuit"))?;
            let aux = (pi.dcp, pi.dcn);
            let ci = conv.get(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
            let (lk, n_ratio) = (p.num("lk")?, p.num("ratio")?);
            if lk <= 0.0 || n_ratio <= 0.0 {
                return Err(format!("{name}: the series inductance and the turns ratio must be positive"));
            }
            let dab = Dab::new(lk, n_ratio, ci.fsw, p.num("c_out")?, tau * p.num("alpha_v")?, p.num("i_max")?, p.num("d_max")?.clamp(0.01, 0.49), p.func("ref"));
            (CtrlKind::Dab(dab), None, aux)
        };
        let ci = conv.get(&cv_id).ok_or_else(|| format!("{name}: the converter is not part of the circuit"))?;
        ctrls.push(Controller { comp: name, kind, ts, next_t: 0.0, legs: ci.legs.clone(), machine: None, dc: (ci.dcp, ci.dcn), modulation: ci.modulation, sense, aux, leg_elems: ci.leg_elems.clone() });
    }

    // ------------------------------------------------------------------ Chrono coupling
    let mut links = vec![];
    if pure {
        // keeps the Chrono clock running for a model without mechanical parts
        cx.sim.shaft_add(1.0, 0.0, 0.0, false)?;
    }
    let gs = if links_wanted.is_empty() { 0 } else { cx.ground_shaft()? };
    for (ei, cid) in links_wanted {
        let Some(&sid) = shaft_ports.get(&(cid, "shaft".to_string())) else { continue };
        if sid == gs {
            cx.log.push(format!("{}: the shaft port is connected to ground only: the built-in rotor mechanics are used", project.comp(cid).map(|c| c.name.as_str()).unwrap_or("")));
            continue;
        }
        let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?;
        let s = cx.sim.shaft_get(sid);
        if let Some(m) = mech_of(&mut elems[ei].kind) {
            m.ext = true;
            m.ext_w0 = s[1];
            m.omega = s[1];
            m.theta = s[0];
        }
        // pole-pair angle consistency of synchronous machines
        if let Kind::Pmsm(m) = &mut elems[ei].kind {
            m.th_e = m.pp * m.mech.theta + m.th_e0;
        }
        links.push(MotorLink { elem: ei, shaft: sid, item });
    }

    let mut circuit = Circuit::new(nets.n_nodes, elems, legs, ctrls, opts)?;
    circuit.init()?;
    let nl = circuit.labels.len();
    for i in 0..nl {
        let (c, n, u) = circuit.labels[i].clone();
        cx.ch(&c, &n, &u, Probe::Circuit(i));
    }
    cx.log.push(format!("circuit: {} nodes, {} elements, {} output channels, {} motor(s) coupled to Chrono shafts", circuit.n_nodes, circuit.elems.len(), nl, links.len()));
    Ok(Some(Runtime { circuit, links, zprobes, pure }))
}

// ----------------------------------------------------------------------------------- AC sweep

/// AC small-signal sweep of the Steady State study around the DC operating point: spectra of
/// amplitude, phase and dB of the circuit channels (and of the impedance probes). Returns true for a
/// model without Chrono components (nothing else to analyse).
pub fn run_ac(b: &mut Built, st: &Study, res: &mut crate::run::CaseResult, say: &mut dyn FnMut(String)) -> Result<bool, String> {
    let Some(rt) = b.circuit.as_mut() else { return Ok(false) };
    let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    rt.circuit.dc_op()?;
    say(format!("AC analysis: {} frequencies {}–{} Hz around the DC operating point", freqs.len(), crate::model::fmt_num(freqs[0]), crate::model::fmt_num(*freqs.last().unwrap())));
    let mut keys: Vec<(String, String, String)> = vec![];
    let mut series: Vec<Vec<Complex64>> = vec![];
    let mut zs: Vec<Vec<Complex64>> = vec![vec![]; rt.zprobes.len()];
    for (fi, f) in freqs.iter().enumerate() {
        let x = rt.circuit.ac_solve(*f, None)?;
        let mut k = 0;
        for e in &rt.circuit.elems {
            if !e.emit {
                continue;
            }
            rt.circuit.ac_emit(e, &x, *f, |l, u, v| {
                if fi == 0 {
                    keys.push((e.comp.clone(), if e.tag.is_empty() { l.to_string() } else { format!("{} {l}", e.tag) }, u.to_string()));
                    series.push(vec![]);
                }
                series[k].push(v);
                k += 1;
            });
        }
        for (zi, (_, p, n)) in rt.zprobes.iter().enumerate() {
            let xz = rt.circuit.ac_solve(*f, Some((*p, *n)))?;
            let v = |nd: usize| if nd == 0 { Complex64::new(0.0, 0.0) } else { xz[nd - 1] };
            zs[zi].push(v(*p) - v(*n));
        }
    }
    let unwrap = |ph: Vec<f64>| -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(ph.len());
        let mut off = 0.0;
        for (i, p) in ph.iter().enumerate() {
            if i > 0 {
                let d = p + off - out[i - 1];
                if d > 180.0 {
                    off -= 360.0 * ((d + 180.0) / 360.0).floor();
                } else if d < -180.0 {
                    off += 360.0 * ((-d + 180.0) / 360.0).floor();
                }
            }
            out.push(p + off);
        }
        out
    };
    let mut n_spec = 0;
    let mut push = |res: &mut crate::run::CaseResult, comp: &str, name: String, unit: &str, data: Vec<f64>| {
        res.spectra.push(crate::wbm_link::Spectrum { comp: comp.into(), name, unit: unit.into(), freq: freqs.clone(), data });
        n_spec += 1;
    };
    for ((comp, label, unit), s) in keys.iter().zip(&series) {
        let amp: Vec<f64> = s.iter().map(|v| v.norm()).collect();
        if amp.iter().all(|a| *a < 1e-30) {
            continue;
        }
        let phase = unwrap(s.iter().map(|v| v.arg().to_degrees()).collect());
        push(res, comp, format!("{label} amplitude"), unit, amp.clone());
        push(res, comp, format!("{label} phase"), "deg", phase);
        if unit == "V" || unit == "A" {
            push(res, comp, format!("{label} magnitude"), "dB", amp.iter().map(|a| 20.0 * a.max(1e-30).log10()).collect());
        }
    }
    for ((name, _, _), z) in rt.zprobes.iter().zip(&zs) {
        push(res, name, "|Z|".into(), "Ω", z.iter().map(|v| v.norm()).collect());
        push(res, name, "Z phase".into(), "deg", unwrap(z.iter().map(|v| v.arg().to_degrees()).collect()));
        push(res, name, "|Z| (dBΩ)".into(), "dB", z.iter().map(|v| 20.0 * v.norm().max(1e-30).log10()).collect());
    }
    if n_spec == 0 {
        return Err("the AC analysis has no excitation: set the AC magnitude of a source or add an Impedance Probe".into());
    }
    say(format!("AC analysis: {n_spec} spectra"));
    Ok(rt.pure)
}

// ----------------------------------------------------------------------------------- model checks

/// Rules of the circuit components: ground, floating pins, source loops, controller wiring.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| super::is_circuit(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: true, comp: c, conn: None, msg: m });
    let warn = |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: false, comp: c, conn: None, msg: m });
    let nets = Nets::new(p);
    let grounds = comps.iter().filter(|c| c.kind == "el_ground").count();
    if grounds == 0 {
        err(out, None, "the circuit has no Electrical Ground (the reference node)".into());
    }
    {
        let cs = &p.study.circuit;
        if !(cs.step == 0.0 || (cs.step.is_finite() && cs.step >= crate::model::MIN_TIME_STEP)) {
            err(out, None, format!("Run Setup: the circuit time step must be 0 (automatic) or at least {} s", crate::model::fmt_sci(crate::model::MIN_TIME_STEP)));
        }
        if !(cs.sw_points.is_finite() && cs.sw_points >= 1.0) {
            err(out, None, "Run Setup: steps per switching period must be at least 1".into());
        }
        if !(cs.reltol > 0.0 && cs.abstol > 0.0) {
            err(out, None, "Run Setup: the circuit tolerances must be positive".into());
        }
    }
    let pure = p.components.iter().all(|c| super::is_circuit(&c.kind) || crate::thermal_net::is_thermal(&c.kind));
    use crate::model::StudyKind;
    if pure && p.study.kind == StudyKind::Modal {
        err(out, None, "a modal analysis does not apply to a pure circuit: use Transient (time domain), Static (DC operating point) or Steady State (AC sweep)".into());
    }
    if p.study.kind == StudyKind::Frequency && pure {
        let ac = comps.iter().any(|c| match c.kind.as_str() {
            "el_vsource" | "el_isource" | "el_pwm" => matches!(c.params.get("ac_mag"), Some(Value::Num(v)) if *v != 0.0) || (!c.params.contains_key("ac_mag") && c.kind != "el_pwm"),
            "el_zprobe" => true,
            _ => false,
        });
        if !ac {
            warn(out, None, "AC sweep without excitation: set the AC magnitude of a source or add an Impedance Probe".into());
        }
    }
    let connected = |c: u32, port: &str| p.connections.iter().any(|x| (x.a.comp == c && x.a.port == port) || (x.b.comp == c && x.b.port == port));
    let mut vparent: Vec<usize> = (0..nets.n_nodes + 1).collect();
    for c in &comps {
        let id = Some(c.id);
        let def = match library::def(&c.kind) {
            Some(d) => d,
            None => continue,
        };
        for pt in def.ports.iter().filter(|x| x.domain == Domain::Electric) {
            if !connected(c.id, &pt.name) {
                let must = matches!((c.kind.as_str(), pt.name.as_str()), ("el_ground", _) | ("el_mosfet" | "el_igbt" | "el_switch", "g") | ("el_half_bridge" | "el_hbridge" | "el_inverter3", "dcp" | "dcn"));
                if must {
                    err(out, id, format!("pin '{}' is not connected", pt.name));
                } else if !matches!(c.kind.as_str(), "el_voltmeter") && !(c.kind == "el_zprobe") && !(c.kind == "el_afe_ctrl" && pt.name == "n") {
                    warn(out, id, format!("pin '{}' is not connected (open)", pt.name));
                }
            }
        }
        // voltage-defined elements: no shorts, no loops
        let vpair = match c.kind.as_str() {
            "el_vsource" | "el_pwm" | "el_vcvs" | "el_ccvs" | "el_ammeter" => Some(("p", "n")),
            _ => None,
        };
        if let Some((a, b)) = vpair {
            let (na, nb) = (nets.n(c.id, a), nets.n(c.id, b));
            let (ra, rb) = (find(&mut vparent, na), find(&mut vparent, nb));
            if na == nb {
                err(out, id, "both pins are on the same node: the source is short-circuited".into());
            } else if ra == rb {
                err(out, id, "closes a loop of voltage sources / ammeters (the circuit equations would be singular)".into());
            } else {
                vparent[ra] = rb;
            }
        }
        // controller sampling time: 0 (automatic) or within [1e-8 s, ∞)
        let step_ok = |c: &crate::model::Component| {
            match c.params.get("ts") {
                Some(Value::Num(v)) => *v == 0.0 || (v.is_finite() && *v >= crate::model::MIN_TIME_STEP),
                _ => true,
            }
        };
        let pos = |k: &str| p.comp(c.id).map(|cc| matches!(cc.params.get(k), Some(Value::Num(v)) if *v <= 0.0)).unwrap_or(false);
        match c.kind.as_str() {
            "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl" if !step_ok(c) => err(out, id, format!("the sampling time must be 0 (automatic) or at least {} s", crate::model::fmt_sci(crate::model::MIN_TIME_STEP))),
            "el_resistor" if pos("r") => warn(out, id, "the resistance is zero or negative (a tiny minimum resistance is used)".into()),
            "el_capacitor" if pos("c") => err(out, id, "the capacitance must be positive".into()),
            "el_inductor" if pos("l") => err(out, id, "the inductance must be positive".into()),
            "el_coupled_inductors" | "el_transformer" => {
                if let Some(Value::Num(k)) = c.params.get("k")
                    && (*k >= 1.0 || *k < 0.0) {
                        err(out, id, "the coupling factor must be in [0, 1)".into());
                    }
            }
            "el_foc" | "el_vhz" | "el_dc_ctrl" => {
                let want_conv = if c.kind == "el_dc_ctrl" { "el_hbridge" } else { "el_inverter3" };
                let want_motor = match c.kind.as_str() {
                    "el_foc" => "el_pmsm",
                    "el_dc_ctrl" => "el_dc_motor",
                    _ => "el_induction",
                };
                let cmd: Vec<_> = nets.partners(c.id, "cmd").into_iter().filter(|(id, pt)| pt == "cmd" && p.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false)).collect();
                if cmd.is_empty() {
                    err(out, id, format!("the cmd port must be wired to the cmd port of a {}", if want_conv == "el_hbridge" { "H-Bridge" } else { "Three-Phase Inverter" }));
                } else if cmd.len() > 1 {
                    err(out, id, "the cmd port is wired to several converters".into());
                }
                let meas: Vec<_> = nets.partners(c.id, "meas").into_iter().filter(|(_, pt)| pt == "sense").collect();
                let ok = meas.iter().filter(|(id, _)| p.comp(*id).map(|x| x.kind == want_motor).unwrap_or(false)).count();
                if ok == 0 && c.kind != "el_vhz" {
                    err(out, id, format!("the meas port must be wired to the sense port of a {}", if want_motor == "el_pmsm" { "PMSM" } else { "DC Motor" }));
                } else if ok > 1 {
                    err(out, id, "the meas port is wired to several machines".into());
                }
                if !meas.is_empty() && ok == 0 && c.kind == "el_vhz" {
                    warn(out, id, "the meas port is only used with a machine (it has no effect here)".into());
                }
            }
            "el_afe_ctrl" | "el_dab_ctrl" => {
                let want_conv = if c.kind == "el_afe_ctrl" { "el_inverter3" } else { "el_hbridge" };
                let cmd: Vec<_> = nets.partners(c.id, "cmd").into_iter().filter(|(id, pt)| pt == "cmd" && p.comp(*id).map(|x| x.kind == want_conv).unwrap_or(false)).collect();
                if cmd.is_empty() {
                    err(out, id, format!("the cmd port must be wired to the cmd port of a {}", if want_conv == "el_hbridge" { "H-Bridge (the secondary bridge)" } else { "Three-Phase Inverter" }));
                } else if cmd.len() > 1 {
                    err(out, id, "the cmd port is wired to several converters".into());
                }
                if c.kind == "el_dab_ctrl" {
                    let pri: Vec<_> = nets.partners(c.id, "pri").into_iter().filter(|(id, pt)| pt == "cmd" && p.comp(*id).map(|x| x.kind == "el_hbridge").unwrap_or(false)).collect();
                    if pri.len() != 1 {
                        err(out, id, "the pri port must be wired to the cmd port of the primary H-Bridge".into());
                    }
                } else if !(connected(c.id, "a") && connected(c.id, "b") && connected(c.id, "c")) {
                    err(out, id, "the grid voltage sense pins a, b, c must be connected (the phase voltages of the grid)".into());
                }
            }
            _ => {}
        }
    }
    // a converter with two controllers
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_inverter3" | "el_hbridge")) {
        let n = nets.partners(c.id, "cmd").iter().filter(|(id, pt)| pt != "cmd" || *id != c.id).count();
        let ctl = nets.partners(c.id, "cmd").iter().filter(|(id, _)| p.comp(*id).map(|x| matches!(x.kind.as_str(), "el_foc" | "el_vhz" | "el_dc_ctrl")).unwrap_or(false)).count();
        if ctl > 1 {
            err(out, Some(c.id), "more than one controller is wired to the cmd port".into());
        }
        let _ = n;
    }
    // motors: sensing without a shaft is fine; a shaft connected to a node that is only ground gets the built-in mechanics
    for c in comps.iter().filter(|c| matches!(c.kind.as_str(), "el_pmsm" | "el_induction" | "el_dc_motor")) {
        if !connected(c.id, "shaft") {
            continue;
        }
        let sh = p.connections.iter().filter(|x| (x.a.comp == c.id && x.a.port == "shaft") || (x.b.comp == c.id && x.b.port == "shaft")).count();
        if sh > 1 {
            warn(out, Some(c.id), "the shaft port is wired more than once: the connected shafts are tied together".into());
        }
    }
    // isolated parts: groups of nodes without a path to ground through any component
    let mut cparent: Vec<usize> = (0..nets.n_nodes + 1).collect();
    for c in &comps {
        let Some(def) = library::def(&c.kind) else { continue };
        let ns: Vec<usize> = def.ports.iter().filter(|x| x.domain == Domain::Electric).map(|x| nets.n(c.id, &x.name)).collect();
        for w in ns.windows(2) {
            let (a, b) = (find(&mut cparent, w[0]), find(&mut cparent, w[1]));
            cparent[a] = b;
        }
    }
    let g = find(&mut cparent, 0);
    if grounds > 0 {
        let mut reported = std::collections::HashSet::new();
        for c in &comps {
            let Some(def) = library::def(&c.kind) else { continue };
            for pt in def.ports.iter().filter(|x| x.domain == Domain::Electric) {
                let n = nets.n(c.id, &pt.name);
                let r = find(&mut cparent, n);
                if r != g && reported.insert(r) {
                    warn(out, Some(c.id), "part of the circuit has no connection to ground (its potential is arbitrary)".into());
                }
            }
        }
    }
}

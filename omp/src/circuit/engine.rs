//! The circuit engine: modified nodal analysis with implicit time integration.
//!
//! * Unknowns: node voltages (node 0 is ground) and branch currents of voltage-defined elements
//!   (voltage sources, inductor windings, controlled sources, transformers, meters, averaged legs).
//! * Time integration: trapezoidal rule (default) or backward Euler with companion models of the
//!   reactive elements; the step after a switching event or a source discontinuity uses backward
//!   Euler (L-stable restart), which suppresses trapezoidal ringing.
//! * Nonlinear devices: ideal / piecewise-linear switches and diodes (PESLite style) resolved by
//!   iterating the on/off states until they are consistent with the solution; Shockley diodes by
//!   Newton iteration with junction voltage limiting.
//! * DC operating point (capacitors open, inductors short) and AC small-signal analysis around it.

use super::control::{hbridge_duties, Controller, CtrlKind, Leg, Meas};
use super::devices::{SwitchKind, SwitchSpec};
use super::linalg::{solve_complex, Lu, Mat};
use super::machines::{y3, Dcm, Im, Pmsm};
use super::thermal::Heat;
use super::waveform::Waveform;
use num_complex::Complex64;

pub type Node = usize;

const GMIN: f64 = 1e-12;
const R_MIN: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    /// never on (diode only)
    Off,
    /// gate pin node: on while V(g) − V(source) > th
    Pin { g: Node, th: f64 },
    /// set by a PWM leg (index into the gate vector: 2·leg = high side, 2·leg + 1 = low side)
    Driven(usize),
}

#[derive(Clone, Debug)]
pub struct Src {
    pub p: Node,
    pub n: Node,
    pub wave: Waveform,
    pub ac_mag: f64,
    pub ac_phase: f64,
    pub last: f64,
}

#[derive(Clone, Debug)]
pub struct Ind {
    pub p: [Node; 2],
    pub n: [Node; 2],
    pub nw: usize,
    pub l: [[f64; 2]; 2],
    pub r: [f64; 2],
    pub ic: [f64; 2],
    pub i0: [f64; 2],
    pub vl0: [f64; 2],
    /// winding resistances at the reference temperature and the thermal model of the winding (single inductors)
    pub r0: [f64; 2],
    pub heat: Option<Heat>,
}

/// Power semiconductor (transistor with anti-parallel diode, or a diode) with loss and thermal models.
#[derive(Clone, Debug)]
pub struct Sw {
    pub d: Node,
    pub s: Node,
    pub gate: Gate,
    pub spec: SwitchSpec,
    // switch states
    pub gate_on: bool,
    pub tr_on: bool,
    pub d_on: bool,
    prev_gate_on: bool,
    prev_d_on: bool,
    // thermal
    pub tj: f64,
    pub tj_max: f64,
    foster: [f64; 3],
    /// case temperature imposed by a thermal network wired to the heat port (°C); the losses of
    /// the steps since the network last read them are collected in `e_step` [J]
    pub ext_case: bool,
    pub t_case: f64,
    pub e_step: f64,
    // effective (temperature dependent) parameters
    r_on: f64,
    v_ce0: f64,
    r_ce: f64,
    vf: f64,
    rd: f64,
    // outputs / previous values
    pub v_ds: f64,
    pub i_tr: f64,
    pub i_d: f64,
    v_ds_prev: f64,
    i_tr_prev: f64,
    i_d_prev: f64,
    pub p_cond: f64,
    pub e_on: f64,
    pub e_off: f64,
    pub e_rr: f64,
    pub e_cond: f64,
}

impl Sw {
    pub fn new(d: Node, s: Node, gate: Gate, spec: SwitchSpec, t_amb: f64) -> Sw {
        let mut sw = Sw {
            d,
            s,
            gate,
            spec,
            gate_on: false,
            tr_on: false,
            d_on: false,
            prev_gate_on: false,
            prev_d_on: false,
            tj: t_amb,
            tj_max: t_amb,
            foster: [0.0; 3],
            ext_case: false,
            t_case: t_amb,
            e_step: 0.0,
            r_on: 0.0,
            v_ce0: 0.0,
            r_ce: 0.0,
            vf: 0.0,
            rd: 0.0,
            v_ds: 0.0,
            i_tr: 0.0,
            i_d: 0.0,
            v_ds_prev: 0.0,
            i_tr_prev: 0.0,
            i_d_prev: 0.0,
            p_cond: 0.0,
            e_on: 0.0,
            e_off: 0.0,
            e_rr: 0.0,
            e_cond: 0.0,
        };
        sw.refresh_params();
        sw
    }

    /// Temperature dependent parameters at the present junction temperature.
    fn refresh_params(&mut self) {
        let sp = &self.spec;
        let dt = if sp.thermal.feedback { self.tj - sp.loss.t_ref } else { 0.0 };
        self.r_on = (sp.r_on * (1.0 + sp.tc_r * dt)).max(R_MIN);
        self.v_ce0 = (sp.v_ce0 + sp.tc_vce * dt).max(0.0);
        self.r_ce = (sp.r_ce * (1.0 + sp.tc_r * dt)).max(R_MIN);
        if let Some(dd) = sp.diode {
            self.vf = (dd.vf + dd.tc_vf * dt).max(0.05);
            self.rd = (dd.rd * (1.0 + dd.tc_rd * dt)).max(R_MIN);
        }
    }

    fn has_tr(&self) -> bool {
        !matches!(self.spec.kind, SwitchKind::Diode)
    }
}

#[derive(Clone, Debug)]
pub struct Meter {
    pub p: Node,
    pub n: Node,
    pub acc: f64,
    pub acc2: f64,
    pub e: f64,
    pub val: f64,
    pub pw: f64,
}

#[derive(Clone, Debug)]
pub enum Kind {
    /// resistor: `r` is the value at the present temperature, `r0` at the reference temperature
    R { a: Node, b: Node, r: f64, r0: f64, heat: Option<Heat> },
    C { a: Node, b: Node, c: f64, ic: f64, v0: f64, i0: f64, i: f64 },
    Ind(Ind),
    V(Src),
    I(Src),
    Vcvs { p: Node, n: Node, cp: Node, cn: Node, mu: f64 },
    Vccs { p: Node, n: Node, cp: Node, cn: Node, gm: f64 },
    Ccvs { p: Node, n: Node, sp: Node, sn: Node, rm: f64 },
    Cccs { p: Node, n: Node, sp: Node, sn: Node, beta: f64 },
    Xfmr { p1: Node, n1: Node, p2: Node, n2: Node, ratio: f64 },
    /// Shockley diode (Newton)
    Diode { a: Node, k: Node, is: f64, nvt: f64, vd: f64, id: f64 },
    Sw(Sw),
    /// averaged converter leg: v_out = d·v_dc+ + (1 − d)·v_dc−
    AvgLeg { dcp: Node, dcn: Node, out: Node, leg: usize, duty: f64 },
    Pmsm(Pmsm),
    Im(Im),
    Dcm(Dcm),
    Voltmeter(Meter),
    Ammeter(Meter),
    /// impedance probe (AC analysis): no circuit equations
    Zprobe { p: Node, n: Node },
    /// sum of the losses of power devices (indices of the elements)
    LossSum { idx: Vec<usize> },
}

/// Mutable thermal node of a component, if it has one.
pub fn heat_mut(kind: &mut Kind) -> Option<&mut Heat> {
    match kind {
        Kind::R { heat, .. } => heat.as_mut(),
        Kind::Ind(l) => l.heat.as_mut(),
        Kind::Pmsm(m) => m.heat.as_mut(),
        Kind::Im(m) => m.heat.as_mut(),
        Kind::Dcm(m) => m.heat.as_mut(),
        _ => None,
    }
}

/// Heat [J] a component dissipated since the last call (losses read by a thermal network).
pub fn take_heat(kind: &mut Kind) -> f64 {
    if let Kind::Sw(s) = kind {
        return std::mem::take(&mut s.e_step);
    }
    heat_mut(kind).map(|h| std::mem::take(&mut h.e_step)).unwrap_or(0.0)
}

/// Imposes the temperature [°C] of a component on a thermal network (case temperature of a power
/// device) and refreshes the temperature dependent resistances.
pub fn set_heat_temp(kind: &mut Kind, t: f64) {
    match kind {
        Kind::Sw(s) => {
            s.t_case = t;
            if s.ext_case && s.spec.thermal.r_jc <= 0.0 {
                s.tj = t;
                s.tj_max = s.tj_max.max(t);
                s.refresh_params();
            }
        }
        Kind::R { r, r0, heat: Some(h), .. } => {
            h.set_temp(t);
            *r = *r0 * h.factor();
        }
        Kind::Ind(l) => {
            if let Some(h) = &mut l.heat {
                h.set_temp(t);
                l.r[0] = l.r0[0] * h.factor();
            }
        }
        Kind::Pmsm(m) => {
            if let Some(h) = &mut m.heat {
                h.set_temp(t);
                m.rs = m.rs0 * h.factor();
            }
        }
        Kind::Im(m) => {
            if let Some(h) = &mut m.heat {
                h.set_temp(t);
                let f = h.factor();
                m.rs = m.rs0 * f;
                m.rr = m.rr0 * f;
            }
        }
        Kind::Dcm(m) => {
            if let Some(h) = &mut m.heat {
                h.set_temp(t);
                m.ra = m.ra0 * h.factor();
            }
        }
        _ => {}
    }
}

/// The thermal node of a component, if it has one.
pub fn heat_of(kind: &Kind) -> Option<&Heat> {
    match kind {
        Kind::R { heat, .. } => heat.as_ref(),
        Kind::Ind(l) => l.heat.as_ref(),
        Kind::Pmsm(m) => m.heat.as_ref(),
        Kind::Im(m) => m.heat.as_ref(),
        Kind::Dcm(m) => m.heat.as_ref(),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct Elem {
    /// name of the component (channel owner) and a label prefix for components made of several devices
    pub comp: String,
    pub tag: String,
    pub kind: Kind,
    /// index of the first branch unknown
    pub br: usize,
    pub emit: bool,
    /// full channel set (otherwise only the main channels of power devices inside converters)
    pub detail: bool,
}

impl Elem {
    pub fn new(comp: &str, tag: &str, kind: Kind) -> Elem {
        Elem { comp: comp.into(), tag: tag.into(), kind, br: 0, emit: true, detail: true }
    }
    fn n_branch(&self) -> usize {
        match &self.kind {
            Kind::Ind(l) => l.nw,
            Kind::V(_) | Kind::Vcvs { .. } | Kind::Cccs { .. } | Kind::Xfmr { .. } | Kind::AvgLeg { .. } | Kind::Dcm(_) | Kind::Ammeter(_) => 1,
            Kind::Ccvs { .. } => 2,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub trapezoidal: bool,
    pub max_iter: usize,
    pub reltol: f64,
    pub abstol: f64,
    /// start from the DC operating point instead of zero state
    pub dc_init: bool,
    pub t_amb: f64,
    /// user step (0: automatic) and steps per switching period of the automatic choice
    pub step: f64,
    pub sw_points: f64,
}

impl Default for Options {
    fn default() -> Options {
        Options { trapezoidal: true, max_iter: 50, reltol: 1e-6, abstol: 1e-9, dc_init: false, t_amb: 25.0, step: 0.0, sw_points: 50.0 }
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Dc,
    Tran { h: f64, be: bool },
}

/// Matrix / right-hand side being stamped.
struct St<'a> {
    a: &'a mut Mat,
    z: &'a mut Vec<f64>,
}

impl St<'_> {
    #[inline]
    fn row(n: Node) -> Option<usize> {
        if n == 0 { None } else { Some(n - 1) }
    }
    #[inline]
    fn m(&mut self, r: Option<usize>, c: Option<usize>, v: f64) {
        if let (Some(r), Some(c)) = (r, c) {
            self.a.add(r, c, v);
        }
    }
    fn cond(&mut self, p: Node, n: Node, g: f64) {
        let (rp, rn) = (Self::row(p), Self::row(n));
        self.m(rp, rp, g);
        self.m(rn, rn, g);
        self.m(rp, rn, -g);
        self.m(rn, rp, -g);
    }
    /// current `i` injected into node `n`
    fn inj(&mut self, n: Node, i: f64) {
        if let Some(r) = Self::row(n) {
            self.z[r] += i;
        }
    }
    fn rhs(&mut self, row: usize, v: f64) {
        self.z[row] += v;
    }
}

/// Circuit with its time-domain state.
pub struct Circuit {
    pub elems: Vec<Elem>,
    pub n_nodes: usize,
    pub legs: Vec<Leg>,
    pub ctrls: Vec<Controller>,
    pub opts: Options,
    pub t: f64,
    n_unk: usize,
    pub x: Vec<f64>,
    a: Mat,
    z: Vec<f64>,
    lu: Option<Lu>,
    a_fact: Vec<f64>,
    gates: Vec<bool>,
    be_next: bool,
    nonlinear: bool,
    pub labels: Vec<(String, String, String)>,
    pub out: Vec<f64>,
    pub stats: Stats,
    /// outer steps taken by [`Circuit::advance`]
    pub h_sub: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub steps: u64,
    pub iterations: u64,
    pub unconverged: u64,
    pub events: u64,
}

fn pnjlim(vnew: f64, vold: f64, vt: f64, vcrit: f64) -> f64 {
    if vnew > vcrit && (vnew - vold).abs() > 2.0 * vt {
        if vold > 0.0 {
            let arg = (vnew - vold) / vt;
            if arg > 0.0 { vold + vt * (2.0 + (arg - 2.0).max(1e-12).ln()) } else { vold - vt * (2.0 + (2.0 - arg).ln()) }
        } else {
            vt * (vnew / vt).max(1e-12).ln()
        }
    } else {
        vnew
    }
}

impl Circuit {
    pub fn new(n_nodes: usize, mut elems: Vec<Elem>, legs: Vec<Leg>, ctrls: Vec<Controller>, opts: Options) -> Result<Circuit, String> {
        let mut nb = 0;
        for e in elems.iter_mut() {
            e.br = nb;
            nb += e.n_branch();
        }
        let n_unk = n_nodes.saturating_sub(1) + nb;
        let nonlinear = elems.iter().any(|e| matches!(e.kind, Kind::Diode { .. }));
        // heated components start at the ambient temperature plus their initial rise
        let t_amb = opts.t_amb;
        for e in elems.iter_mut() {
            match &mut e.kind {
                Kind::R { r, r0, heat: Some(h), .. } => {
                    h.init(t_amb);
                    *r = *r0 * h.factor();
                }
                Kind::Ind(l) => {
                    if let Some(h) = &mut l.heat {
                        h.init(t_amb);
                        l.r[0] = l.r0[0] * h.factor();
                    }
                }
                Kind::Pmsm(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.rs = m.rs0 * h.factor();
                    }
                }
                Kind::Im(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        let f = h.factor();
                        m.rs = m.rs0 * f;
                        m.rr = m.rr0 * f;
                    }
                }
                Kind::Dcm(m) => {
                    if let Some(h) = &mut m.heat {
                        h.init(t_amb);
                        m.ra = m.ra0 * h.factor();
                    }
                }
                _ => {}
            }
        }
        let gates = vec![false; legs.len() * 2];
        let mut c = Circuit {
            elems,
            n_nodes,
            legs,
            ctrls,
            opts,
            t: 0.0,
            n_unk,
            x: vec![0.0; n_unk],
            a: Mat::zeros(n_unk),
            z: vec![0.0; n_unk],
            lu: None,
            a_fact: vec![],
            gates,
            be_next: true,
            nonlinear,
            labels: vec![],
            out: vec![],
            stats: Stats::default(),
            h_sub: 0.0,
        };
        // channel labels from a dummy emission
        let mut labels = vec![];
        for e in &c.elems {
            if !e.emit {
                continue;
            }
            emit(e, &c.x, c.n_nodes, 0.0, &mut |l, u, _| labels.push((e.comp.clone(), if e.tag.is_empty() { l.to_string() } else { format!("{} {l}", e.tag) }, u.to_string())));
        }
        for k in &c.ctrls {
            let names: &[(&str, &str)] = match &k.kind {
                CtrlKind::Foc(_) => &[("speed reference", "rad/s"), ("torque reference", "N·m"), ("id reference", "A"), ("iq reference", "A"), ("id", "A"), ("iq", "A"), ("vd command", "V"), ("vq command", "V")],
                CtrlKind::Vhz(_) => &[("stator frequency", "Hz"), ("voltage amplitude", "V")],
                CtrlKind::Dc(_) => &[("speed reference", "rad/s"), ("current reference", "A"), ("voltage command", "V")],
            };
            for (n, u) in names {
                labels.push((k.comp.clone(), n.to_string(), u.to_string()));
            }
        }
        c.labels = labels;
        c.out = vec![0.0; c.labels.len()];
        for (i, k) in c.ctrls.iter_mut().enumerate() {
            let _ = i;
            k.count = 0;
        }
        Ok(c)
    }

    fn volt(x: &[f64], n: Node) -> f64 {
        if n == 0 { 0.0 } else { x[n - 1] }
    }

    /// Whether the circuit has any switching legs or sources with a characteristic frequency.
    pub fn auto_step(&self, dt: f64) -> f64 {
        if self.opts.step > 0.0 {
            return self.opts.step.min(dt);
        }
        let mut h = dt;
        let pts = self.opts.sw_points.max(4.0);
        for l in &self.legs {
            // the dead time is resolved by at least one step
            if l.dead > 0.0 && self.elems.iter().any(|e| matches!(e.kind, Kind::Sw(_))) {
                h = h.min(l.dead);
            }
            if l.fsw > 0.0 {
                // averaged legs do not need to resolve the carrier, switching ones do
                let sw = self.elems.iter().any(|e| matches!(e.kind, Kind::Sw(_)));
                if sw {
                    h = h.min(1.0 / (l.fsw * pts));
                }
            }
        }
        for e in &self.elems {
            match &e.kind {
                Kind::V(s) | Kind::I(s) => {
                    let f = s.wave.freq_hint();
                    if f > 0.0 {
                        h = h.min(1.0 / (f * 40.0));
                    }
                }
                Kind::Sw(s) => {
                    if let Gate::Pin { .. } = s.gate {
                        // gate driven by a source: handled by the source frequency
                    }
                }
                _ => {}
            }
        }
        for k in &self.ctrls {
            h = h.min(k.ts);
        }
        h.max(1e-12)
    }

    // ------------------------------------------------------------------------------ stamping

    fn stamp(&mut self, mode: Mode, t: f64) {
        let nn = self.n_nodes;
        self.a.clear();
        self.z.iter_mut().for_each(|v| *v = 0.0);
        let mut st = St { a: &mut self.a, z: &mut self.z };
        for k in 1..nn {
            st.a.add(k - 1, k - 1, GMIN);
        }
        for e in &self.elems {
            stamp_elem(e, &mut st, mode, t, nn);
        }
    }

    // ------------------------------------------------------------------------------ solving

    fn solve_linear(&mut self) -> Result<Vec<f64>, String> {
        if self.n_unk == 0 {
            return Ok(vec![]);
        }
        if self.lu.is_none() || self.a_fact != self.a.a {
            self.lu = Lu::factor(&self.a);
            self.a_fact = self.a.a.clone();
        }
        match &self.lu {
            Some(lu) => Ok(lu.solve(&self.z)),
            None => Err("the circuit equations are singular: check for a missing ground, floating nodes without a DC path, a loop of voltage sources / inductors, or a cut set of current sources".into()),
        }
    }

    /// Resolves nonlinear devices and switch states for the step at time `t`.
    fn solve_step(&mut self, mode: Mode, t: f64) -> Result<(), String> {
        let mut xk = self.x.clone();
        let mut converged = false;
        let max = self.opts.max_iter.max(2);
        for it in 0..max {
            // Newton operating points of Shockley diodes
            if self.nonlinear {
                for e in self.elems.iter_mut() {
                    if let Kind::Diode { a, k, is, nvt, vd, id } = &mut e.kind {
                        let vnew = Self::volt(&xk, *a) - Self::volt(&xk, *k);
                        let vcrit = *nvt * (*nvt / (std::f64::consts::SQRT_2 * *is)).ln();
                        *vd = pnjlim(vnew, *vd, *nvt, vcrit);
                        *id = *is * ((*vd / *nvt).min(80.0).exp() - 1.0);
                    }
                }
            }
            self.stamp(mode, t);
            let xn = self.solve_linear()?;
            self.stats.iterations += 1;
            let changed = self.update_states(&xn);
            let mut dev = 0.0f64;
            if self.nonlinear {
                for (a, b) in xn.iter().zip(&xk) {
                    dev = dev.max((a - b).abs() - (self.opts.abstol + self.opts.reltol * a.abs().max(b.abs())));
                }
            }
            xk = xn;
            if !changed && dev <= 0.0 {
                converged = true;
                let _ = it;
                break;
            }
        }
        if !converged {
            self.stats.unconverged += 1;
        }
        self.x = xk;
        Ok(())
    }

    /// Re-evaluates the on / off states of switches and diodes for the trial solution; true if any changed.
    fn update_states(&mut self, x: &[f64]) -> bool {
        let mut changed = false;
        for e in self.elems.iter_mut() {
            if let Kind::Sw(s) = &mut e.kind {
                let v = Self::volt(x, s.d) - Self::volt(x, s.s);
                // gate
                let g = match s.gate {
                    Gate::Off => false,
                    Gate::Driven(_) => s.gate_on,
                    Gate::Pin { g, th } => Self::volt(x, g) - Self::volt(x, s.s) > th,
                };
                if g != s.gate_on {
                    s.gate_on = g;
                    changed = true;
                }
                // transistor branch of an IGBT: conducts while the current is positive
                if s.spec.kind == SwitchKind::Igbt {
                    let on = if !s.gate_on {
                        false
                    } else if s.tr_on {
                        (v - s.v_ce0) / s.r_ce >= -1e-9
                    } else {
                        v > s.v_ce0 + 1e-9
                    };
                    if on != s.tr_on {
                        s.tr_on = on;
                        changed = true;
                    }
                }
                // diode: anode = source, cathode = drain
                if s.spec.diode.is_some() {
                    let vd = -v;
                    let on = if s.d_on { (vd - s.vf) / s.rd >= -1e-9 } else { vd > s.vf + 1e-9 };
                    if on != s.d_on {
                        s.d_on = on;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    // ------------------------------------------------------------------------------ time stepping

    fn run_controllers(&mut self, t: f64) {
        for ci in 0..self.ctrls.len() {
            if self.ctrls[ci].count == 0 {
                let ctrl_dc = self.ctrls[ci].dc;
                let vdc = Self::volt(&self.x, ctrl_dc.0) - Self::volt(&self.x, ctrl_dc.1);
                let mut m = Meas { vdc, ..Default::default() };
                if let Some(mi) = self.ctrls[ci].machine {
                    match &self.elems[mi].kind {
                        Kind::Pmsm(p) => {
                            let (i, th, w) = p.meas();
                            m.iabc = i;
                            m.th_e = th;
                            m.omega_m = w;
                        }
                        Kind::Im(p) => {
                            m.iabc = p.iabc;
                            m.th_e = p.th_e;
                            m.omega_m = p.mech.omega;
                        }
                        Kind::Dcm(p) => {
                            m.i_dc = p.i;
                            m.omega_m = p.mech.omega;
                        }
                        _ => {}
                    }
                }
                let ts = self.ctrls[ci].ts;
                let modulation = self.ctrls[ci].modulation;
                let legs = self.ctrls[ci].legs.clone();
                let vdc_used = if m.vdc > 1.0 { m.vdc } else { 1.0 };
                match &mut self.ctrls[ci].kind {
                    CtrlKind::Foc(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Vhz(f) => {
                        let v = f.sample(t, ts, &m);
                        let d = modulation.duties(v, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                    CtrlKind::Dc(f) => {
                        let u = f.sample(t, ts, &m);
                        let d = hbridge_duties(u, if m.vdc > 1.0 { m.vdc } else { f.vdc_nom });
                        for (k, l) in legs.iter().enumerate() {
                            self.legs[*l].duty = d[k];
                        }
                    }
                }
                let _ = vdc_used;
            }
            let c = &mut self.ctrls[ci];
            c.count = (c.count + 1) % c.every.max(1);
        }
    }

    /// Duty ratios of legs driven by a time function or mirrored from another leg.
    fn refresh_duties(&mut self, t: f64) {
        for l in self.legs.iter_mut() {
            if let Some(f) = &l.duty_fn {
                l.duty = f.eval(t);
            }
        }
        for k in 0..self.legs.len() {
            if let Some(m) = self.legs[k].mirror {
                self.legs[k].duty = 1.0 - self.legs[m].duty;
            }
        }
    }

    /// Prepares the step to `t + h`: controllers, gate commands, source steps, machine equivalents.
    fn pre_step(&mut self, h: f64) {
        let t = self.t;
        let t1 = t + h;
        self.run_controllers(t);
        self.refresh_duties(t1);
        for (k, l) in self.legs.iter_mut().enumerate() {
            if l.update(t1) {
                self.be_next = true;
            }
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        let gates = &self.gates;
        let legs = &self.legs;
        let mut jump = false;
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    if let Gate::Driven(k) = s.gate {
                        s.gate_on = gates[k];
                    }
                }
                Kind::AvgLeg { leg, duty, .. } => *duty = legs[*leg].duty,
                Kind::V(s) | Kind::I(s) => {
                    let v = s.wave.eval(t1);
                    let span = match &s.wave {
                        Waveform::Pulse { v1, v2, .. } => (v2 - v1).abs(),
                        Waveform::Pwm { lo, hi, .. } => (hi - lo).abs(),
                        _ => f64::INFINITY,
                    };
                    if span.is_finite() && (v - s.last).abs() > 0.05 * span {
                        jump = true;
                    }
                    s.last = v;
                }
                Kind::Pmsm(m) => m.prepare(t, h),
                Kind::Im(m) => m.prepare(t, h),
                _ => {}
            }
        }
        if jump {
            self.be_next = true;
        }
    }

    /// One time step of length `h`.
    pub fn step(&mut self, h: f64) -> Result<(), String> {
        self.pre_step(h);
        let be = !self.opts.trapezoidal || self.be_next;
        self.be_next = false;
        let t1 = self.t + h;
        self.solve_step(Mode::Tran { h, be }, t1)?;
        let events = self.commit(h, be);
        if events {
            self.be_next = true;
            self.stats.events += 1;
        }
        self.t = t1;
        self.stats.steps += 1;
        self.collect();
        Ok(())
    }

    /// Updates element histories from the accepted solution; true if a switching event happened.
    fn commit(&mut self, h: f64, be: bool) -> bool {
        let nn = self.n_nodes;
        let x = self.x.clone();
        let t1 = self.t + h;
        let k = if be { 1.0 / h } else { 2.0 / h };
        let hist = if be { 0.0 } else { 1.0 };
        let mut event = false;
        let t_amb = self.opts.t_amb;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, c, v0, i0, i, .. } => {
                    let v = Self::volt(&x, *a) - Self::volt(&x, *b);
                    *i = k * *c * (v - *v0) - hist * *i0;
                    *v0 = v;
                    *i0 = *i;
                }
                Kind::R { a, b, r, r0, heat } => {
                    if let Some(hh) = heat {
                        let v = Self::volt(&x, *a) - Self::volt(&x, *b);
                        let f = hh.step(v * v / r.max(R_MIN), h, t_amb);
                        *r = *r0 * f;
                    }
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        let cur = x[nn - 1 + br + w];
                        let v = Self::volt(&x, l.p[w]) - Self::volt(&x, l.n[w]);
                        l.vl0[w] = v - l.r[w].max(R_MIN) * cur;
                        l.i0[w] = cur;
                    }
                    if let Some(hh) = &mut l.heat {
                        let cur = x[nn - 1 + br];
                        let f = hh.step(l.r[0] * cur * cur, h, t_amb);
                        l.r[0] = l.r0[0] * f;
                    }
                }
                Kind::Diode { a, k: kk, id, .. } => {
                    let _ = (a, kk, id);
                }
                Kind::Sw(s) => {
                    let v = Self::volt(&x, s.d) - Self::volt(&x, s.s);
                    let i_tr = if s.has_tr() {
                        match s.spec.kind {
                            SwitchKind::Igbt => {
                                if s.tr_on { (v - s.v_ce0) / s.r_ce } else { s.spec.g_off * v }
                            }
                            _ => {
                                if s.gate_on { v / s.r_on } else { s.spec.g_off * v }
                            }
                        }
                    } else {
                        0.0
                    };
                    let i_d = match s.spec.diode {
                        Some(_) => {
                            if s.d_on { (-v - s.vf) / s.rd } else { s.spec.g_off * (-v) }
                        }
                        None => 0.0,
                    };
                    // switching energies at the events of this step
                    let mut e_ev = 0.0;
                    let loss = s.spec.loss;
                    if s.has_tr() && s.gate_on && !s.prev_gate_on {
                        let en = loss.turn_on(i_tr, s.v_ds_prev, s.tj);
                        s.e_on += en;
                        e_ev += en;
                    }
                    if s.has_tr() && !s.gate_on && s.prev_gate_on {
                        let en = loss.turn_off(s.i_tr_prev, v, s.tj);
                        s.e_off += en;
                        e_ev += en;
                    }
                    if s.prev_d_on && !s.d_on && s.i_d_prev > 0.0 {
                        let en = loss.recovery(s.i_d_prev, v, s.tj);
                        s.e_rr += en;
                        e_ev += en;
                    }
                    if s.gate_on != s.prev_gate_on || s.d_on != s.prev_d_on {
                        event = true;
                    }
                    s.p_cond = (v * i_tr).max(0.0) + (-v * i_d).max(0.0);
                    s.e_cond += s.p_cond * h;
                    s.v_ds_prev = v;
                    s.i_tr_prev = i_tr;
                    s.i_d_prev = i_d;
                    s.v_ds = v;
                    s.i_tr = i_tr;
                    s.i_d = i_d;
                    s.prev_gate_on = s.gate_on;
                    s.prev_d_on = s.d_on;
                    // thermal network: Foster stages driven by the dissipated power
                    let th = s.spec.thermal;
                    let p_loss = s.p_cond + e_ev / h;
                    if s.ext_case {
                        // case on a thermal network: junction = case + Foster junction → case stages
                        s.e_step += p_loss * h;
                        let rs = [th.r_jc * th.frac1, th.r_jc * (1.0 - th.frac1)];
                        let taus = [th.tau1.max(1e-9), th.tau2.max(1e-9)];
                        let mut sum = 0.0;
                        for j in 0..2 {
                            let a = (-h / taus[j]).exp();
                            s.foster[j] = s.foster[j] * a + rs[j] * p_loss * (1.0 - a);
                            sum += s.foster[j];
                        }
                        s.tj = (s.t_case + sum).min(500.0);
                    } else if th.r_jc > 0.0 || th.r_ca > 0.0 {
                        let p = p_loss;
                        // third stage: heat sink (large thermal mass, 1 s)
                        let rs = [th.r_jc * th.frac1, th.r_jc * (1.0 - th.frac1), th.r_ca];
                        let taus = [th.tau1.max(1e-9), th.tau2.max(1e-9), 1.0];
                        let mut sum = 0.0;
                        for j in 0..3 {
                            let a = (-h / taus[j]).exp();
                            s.foster[j] = s.foster[j] * a + rs[j] * p * (1.0 - a);
                            sum += s.foster[j];
                        }
                        s.tj = (t_amb + sum).min(500.0);
                    } else {
                        s.tj = t_amb;
                    }
                    s.tj_max = s.tj_max.max(s.tj);
                    s.refresh_params();
                }
                Kind::Pmsm(m) => {
                    let v = [Self::volt(&x, m.nodes[0]), Self::volt(&x, m.nodes[1]), Self::volt(&x, m.nodes[2])];
                    m.commit(t1, h, v);
                    if let Some(hh) = &mut m.heat {
                        m.rs = m.rs0 * hh.step(m.p_cu, h, t_amb);
                    }
                }
                Kind::Im(m) => {
                    let v = [Self::volt(&x, m.nodes[0]), Self::volt(&x, m.nodes[1]), Self::volt(&x, m.nodes[2])];
                    m.commit(t1, h, v);
                    if let Some(hh) = &mut m.heat {
                        let f = hh.step(m.p_cu, h, t_amb);
                        m.rs = m.rs0 * f;
                        m.rr = m.rr0 * f;
                    }
                }
                Kind::Dcm(m) => {
                    let cur = x[nn - 1 + br];
                    let v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                    let vl = v - m.ra * cur - m.k * m.mech.predict(self.t, h);
                    m.commit(t1, h, v, cur, vl);
                    if let Some(hh) = &mut m.heat {
                        m.ra = m.ra0 * hh.step(m.p_cu, h, t_amb);
                    }
                }
                Kind::Voltmeter(m) => {
                    let v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                    m.val = v;
                    m.acc += v * h;
                    m.acc2 += v * v * h;
                }
                Kind::Ammeter(m) => {
                    let cur = x[nn - 1 + br];
                    m.val = cur;
                    m.pw = Self::volt(&x, m.p) * cur;
                    m.acc += cur * h;
                    m.acc2 += cur * cur * h;
                    m.e += m.pw * h;
                }
                _ => {}
            }
        }
        event
    }

    /// Refreshes the output vector from the element states.
    pub fn collect(&mut self) {
        let mut o = Vec::with_capacity(self.out.len());
        let t = self.t;
        for e in &self.elems {
            if !e.emit {
                continue;
            }
            if let Kind::LossSum { idx } = &e.kind {
                let tt = t.max(1e-12);
                let (mut cond, mut sw, mut tmax) = (0.0, 0.0, self.opts.t_amb);
                for i in idx {
                    if let Kind::Sw(s) = &self.elems[*i].kind {
                        cond += s.e_cond;
                        sw += s.e_on + s.e_off + s.e_rr;
                        tmax = f64::max(tmax, s.tj_max);
                    }
                }
                o.extend([cond / tt, sw / tt, (cond + sw) / tt, tmax]);
                continue;
            }
            emit(e, &self.x, self.n_nodes, t, &mut |_, _, v| o.push(v));
        }
        for c in &self.ctrls {
            match &c.kind {
                CtrlKind::Foc(f) => o.extend([f.w_ref, f.t_ref, f.idq_ref[0], f.idq_ref[1], f.idq[0], f.idq[1], f.vdq[0], f.vdq[1]]),
                CtrlKind::Vhz(f) => o.extend([f.f, f.vpk]),
                CtrlKind::Dc(f) => o.extend([f.w_ref, f.i_ref, f.u]),
            }
        }
        self.out = o;
    }

    /// Advances by `dt` with sub-steps of at most the automatic / configured step.
    pub fn advance(&mut self, dt: f64) -> Result<(), String> {
        let h0 = self.auto_step(dt);
        let n = ((dt / h0) - 1e-9).ceil().max(1.0) as usize;
        let h = dt / n as f64;
        self.h_sub = h;
        for c in self.ctrls.iter_mut() {
            c.every = ((c.ts / h).round() as usize).max(1);
        }
        for _ in 0..n {
            self.step(h)?;
        }
        Ok(())
    }

    /// Prepares the time loop with sub-steps `h` (controllers' sampling in steps).
    pub fn set_step(&mut self, h: f64) {
        self.h_sub = h;
        for c in self.ctrls.iter_mut() {
            c.every = ((c.ts / h).round() as usize).max(1);
        }
    }

    /// Initial state: zero (with element initial conditions) or the DC operating point.
    pub fn init(&mut self) -> Result<(), String> {
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::C { ic, v0, i0, .. } => {
                    *v0 = *ic;
                    *i0 = 0.0;
                }
                Kind::Ind(l) => {
                    l.i0 = l.ic;
                    l.vl0 = [0.0; 2];
                }
                _ => {}
            }
        }
        // gate commands at t = 0
        self.refresh_duties(0.0);
        for (k, l) in self.legs.iter_mut().enumerate() {
            l.update(0.0);
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        for e in self.elems.iter_mut() {
            if let Kind::Sw(s) = &mut e.kind
                && let Gate::Driven(k) = s.gate {
                    s.gate_on = self.gates[k];
                    s.prev_gate_on = s.gate_on;
                }
            if let Kind::AvgLeg { leg, duty, .. } = &mut e.kind {
                *duty = self.legs[*leg].duty;
            }
        }
        if self.opts.dc_init {
            self.dc_op()?;
        }
        self.be_next = true;
        self.collect();
        Ok(())
    }

    /// DC operating point at t = 0 (sources at their DC value, capacitors open, inductors short).
    pub fn dc_op(&mut self) -> Result<(), String> {
        self.refresh_duties(0.0);
        for (k, l) in self.legs.iter_mut().enumerate() {
            l.update(0.0);
            self.gates[2 * k] = l.gate_hi;
            self.gates[2 * k + 1] = l.gate_lo;
        }
        for e in self.elems.iter_mut() {
            match &mut e.kind {
                Kind::Sw(s) => {
                    if let Gate::Driven(k) = s.gate {
                        s.gate_on = self.gates[k];
                    }
                }
                Kind::AvgLeg { leg, duty, .. } => *duty = self.legs[*leg].duty,
                _ => {}
            }
        }
        self.solve_step(Mode::Dc, 0.0)?;
        let x = self.x.clone();
        let nn = self.n_nodes;
        for e in self.elems.iter_mut() {
            let br = e.br;
            match &mut e.kind {
                Kind::C { a, b, v0, i0, i, .. } => {
                    *v0 = Self::volt(&x, *a) - Self::volt(&x, *b);
                    *i0 = 0.0;
                    *i = 0.0;
                }
                Kind::Ind(l) => {
                    for w in 0..l.nw {
                        l.i0[w] = x[nn - 1 + br + w];
                        l.vl0[w] = 0.0;
                    }
                }
                Kind::Sw(s) => {
                    let v = Self::volt(&x, s.d) - Self::volt(&x, s.s);
                    s.v_ds = v;
                    s.v_ds_prev = v;
                    s.i_tr = if s.has_tr() {
                        match s.spec.kind {
                            SwitchKind::Igbt => if s.tr_on { (v - s.v_ce0) / s.r_ce } else { s.spec.g_off * v },
                            _ => if s.gate_on { v / s.r_on } else { s.spec.g_off * v },
                        }
                    } else {
                        0.0
                    };
                    s.i_d = if s.spec.diode.is_some() { if s.d_on { (-v - s.vf) / s.rd } else { s.spec.g_off * (-v) } } else { 0.0 };
                    s.i_tr_prev = s.i_tr;
                    s.i_d_prev = s.i_d;
                    s.prev_gate_on = s.gate_on;
                    s.prev_d_on = s.d_on;
                    s.p_cond = (s.v_ds * s.i_tr).max(0.0) + (-s.v_ds * s.i_d).max(0.0);
                }
                Kind::Dcm(m) => {
                    m.i = x[nn - 1 + br];
                    m.v = Self::volt(&x, m.p) - Self::volt(&x, m.n);
                    m.te = m.k * m.i;
                }
                Kind::Voltmeter(m) => m.val = Self::volt(&x, m.p) - Self::volt(&x, m.n),
                Kind::Ammeter(m) => {
                    m.val = x[nn - 1 + br];
                    m.pw = Self::volt(&x, m.p) * m.val;
                }
                _ => {}
            }
        }
        self.collect();
        Ok(())
    }

    // ------------------------------------------------------------------------------ AC analysis

    /// Complex node voltages and branch currents at frequency `f` [Hz] around the present state.
    /// `inject`: a unit test current from the second to the first node with all sources zeroed
    /// (impedance measurement) instead of the AC source excitation.
    pub fn ac_solve(&self, f: f64, inject: Option<(Node, Node)>) -> Result<Vec<Complex64>, String> {
        let n = self.n_unk;
        let w = std::f64::consts::TAU * f;
        let mut a = vec![Complex64::new(0.0, 0.0); n * n];
        let mut z = vec![Complex64::new(0.0, 0.0); n];
        let nn = self.n_nodes;
        let mut add = |r: Option<usize>, c: Option<usize>, v: Complex64, a: &mut Vec<Complex64>| {
            if let (Some(r), Some(c)) = (r, c) {
                a[r * n + c] += v;
            }
        };
        let rw = |nd: Node| if nd == 0 { None } else { Some(nd - 1) };
        let cm = |re: f64, im: f64| Complex64::new(re, im);
        let zero_src = inject.is_some();
        for k in 1..nn {
            a[(k - 1) * n + k - 1] += cm(GMIN, 0.0);
        }
        let admit = |p: Node, q: Node, y: Complex64, a: &mut Vec<Complex64>, add: &mut dyn FnMut(Option<usize>, Option<usize>, Complex64, &mut Vec<Complex64>)| {
            let (rp, rq) = (rw(p), rw(q));
            add(rp, rp, y, a);
            add(rq, rq, y, a);
            add(rp, rq, -y, a);
            add(rq, rp, -y, a);
        };
        for e in &self.elems {
            let b = nn - 1 + e.br;
            match &e.kind {
                Kind::R { a: p, b: q, r, .. } => admit(*p, *q, cm(1.0 / r.max(R_MIN), 0.0), &mut a, &mut add),
                Kind::C { a: p, b: q, c, .. } => admit(*p, *q, cm(0.0, w * c), &mut a, &mut add),
                Kind::Ind(l) => {
                    for k in 0..l.nw {
                        add(rw(l.p[k]), Some(b + k), cm(1.0, 0.0), &mut a);
                        add(rw(l.n[k]), Some(b + k), cm(-1.0, 0.0), &mut a);
                        add(Some(b + k), rw(l.p[k]), cm(1.0, 0.0), &mut a);
                        add(Some(b + k), rw(l.n[k]), cm(-1.0, 0.0), &mut a);
                        for j in 0..l.nw {
                            let rr = if j == k { l.r[k].max(R_MIN) } else { 0.0 };
                            add(Some(b + k), Some(b + j), cm(-rr, -w * l.l[k][j]), &mut a);
                        }
                    }
                }
                // a voltage source wired across the probe terminals is opened (branch current 0): the
                // probe then measures the impedance that source drives (zeroed, it would short the probe)
                Kind::V(s) if inject.is_some_and(|(p, q)| (s.p == p && s.n == q) || (s.p == q && s.n == p)) => {
                    add(Some(b), Some(b), cm(1.0, 0.0), &mut a);
                }
                Kind::V(s) => {
                    add(rw(s.p), Some(b), cm(1.0, 0.0), &mut a);
                    add(rw(s.n), Some(b), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(s.p), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(s.n), cm(-1.0, 0.0), &mut a);
                    if !zero_src {
                        z[b] += Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians());
                    }
                }
                Kind::I(s) => {
                    if !zero_src {
                        let c = Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians());
                        if let Some(r) = rw(s.p) {
                            z[r] += c;
                        }
                        if let Some(r) = rw(s.n) {
                            z[r] -= c;
                        }
                    }
                }
                Kind::Vcvs { p, n: q, cp, cn, mu } => {
                    add(rw(*p), Some(b), cm(1.0, 0.0), &mut a);
                    add(rw(*q), Some(b), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(*p), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(*q), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(*cp), cm(-mu, 0.0), &mut a);
                    add(Some(b), rw(*cn), cm(*mu, 0.0), &mut a);
                }
                Kind::Vccs { p, n: q, cp, cn, gm } => {
                    add(rw(*p), rw(*cp), cm(-gm, 0.0), &mut a);
                    add(rw(*p), rw(*cn), cm(*gm, 0.0), &mut a);
                    add(rw(*q), rw(*cp), cm(*gm, 0.0), &mut a);
                    add(rw(*q), rw(*cn), cm(-gm, 0.0), &mut a);
                }
                Kind::Ccvs { p, n: q, sp, sn, rm } => {
                    // sense branch b (0 V), output branch b + 1
                    add(rw(*sp), Some(b), cm(1.0, 0.0), &mut a);
                    add(rw(*sn), Some(b), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(*sp), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(*sn), cm(-1.0, 0.0), &mut a);
                    add(rw(*p), Some(b + 1), cm(1.0, 0.0), &mut a);
                    add(rw(*q), Some(b + 1), cm(-1.0, 0.0), &mut a);
                    add(Some(b + 1), rw(*p), cm(1.0, 0.0), &mut a);
                    add(Some(b + 1), rw(*q), cm(-1.0, 0.0), &mut a);
                    add(Some(b + 1), Some(b), cm(-rm, 0.0), &mut a);
                }
                Kind::Cccs { p, n: q, sp, sn, beta } => {
                    add(rw(*sp), Some(b), cm(1.0, 0.0), &mut a);
                    add(rw(*sn), Some(b), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(*sp), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(*sn), cm(-1.0, 0.0), &mut a);
                    add(rw(*p), Some(b), cm(-beta, 0.0), &mut a);
                    add(rw(*q), Some(b), cm(*beta, 0.0), &mut a);
                }
                Kind::Xfmr { p1, n1, p2, n2, ratio } => {
                    add(rw(*p1), Some(b), cm(1.0, 0.0), &mut a);
                    add(rw(*n1), Some(b), cm(-1.0, 0.0), &mut a);
                    add(rw(*p2), Some(b), cm(-ratio, 0.0), &mut a);
                    add(rw(*n2), Some(b), cm(*ratio, 0.0), &mut a);
                    add(Some(b), rw(*p1), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(*n1), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(*p2), cm(-ratio, 0.0), &mut a);
                    add(Some(b), rw(*n2), cm(*ratio, 0.0), &mut a);
                }
                Kind::Diode { a: p, k: q, is, nvt, vd, .. } => {
                    let g = is / nvt * (vd / nvt).min(80.0).exp();
                    admit(*p, *q, cm(g + GMIN, 0.0), &mut a, &mut add);
                }
                Kind::Sw(s) => {
                    if s.has_tr() {
                        match s.spec.kind {
                            SwitchKind::Igbt => admit(s.d, s.s, cm(if s.tr_on { 1.0 / s.r_ce } else { s.spec.g_off }, 0.0), &mut a, &mut add),
                            _ => admit(s.d, s.s, cm(if s.gate_on { 1.0 / s.r_on } else { s.spec.g_off }, 0.0), &mut a, &mut add),
                        }
                    }
                    if s.spec.diode.is_some() {
                        admit(s.d, s.s, cm(if s.d_on { 1.0 / s.rd } else { s.spec.g_off }, 0.0), &mut a, &mut add);
                    }
                }
                Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
                    add(rw(*dcp), Some(b), cm(-duty, 0.0), &mut a);
                    add(rw(*dcn), Some(b), cm(-(1.0 - duty), 0.0), &mut a);
                    add(rw(*out), Some(b), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(*out), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(*dcp), cm(-duty, 0.0), &mut a);
                    add(Some(b), rw(*dcn), cm(-(1.0 - duty), 0.0), &mut a);
                }
                Kind::Dcm(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0), &mut a);
                    add(rw(m.n), Some(b), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(m.p), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(m.n), cm(-1.0, 0.0), &mut a);
                    add(Some(b), Some(b), cm(-m.ra.max(R_MIN), -w * m.la), &mut a);
                }
                Kind::Ammeter(m) => {
                    add(rw(m.p), Some(b), cm(1.0, 0.0), &mut a);
                    add(rw(m.n), Some(b), cm(-1.0, 0.0), &mut a);
                    add(Some(b), rw(m.p), cm(1.0, 0.0), &mut a);
                    add(Some(b), rw(m.n), cm(-1.0, 0.0), &mut a);
                }
                // three-phase machines are not part of the small-signal model (open terminals)
                Kind::Pmsm(_) | Kind::Im(_) | Kind::Voltmeter(_) | Kind::Zprobe { .. } | Kind::LossSum { .. } => {}
            }
        }
        if let Some((p, q)) = inject {
            if let Some(r) = rw(p) {
                z[r] += cm(1.0, 0.0);
            }
            if let Some(r) = rw(q) {
                z[r] -= cm(1.0, 0.0);
            }
        }
        solve_complex(n, &mut a, &mut z).ok_or_else(|| "the AC circuit equations are singular".to_string())
    }

    /// Complex value of an element's channels in an AC solution: (label, unit, value).
    pub fn ac_emit(&self, e: &Elem, xs: &[Complex64], f: f64, mut out: impl FnMut(&str, &str, Complex64)) {
        let nn = self.n_nodes;
        let w = std::f64::consts::TAU * f;
        let v = |n: Node| if n == 0 { Complex64::new(0.0, 0.0) } else { xs[n - 1] };
        let br = nn - 1 + e.br;
        match &e.kind {
            Kind::R { a, b, r, .. } => {
                let vv = v(*a) - v(*b);
                out("voltage", "V", vv);
                out("current", "A", vv / r.max(R_MIN));
            }
            Kind::C { a, b, c, .. } => {
                let vv = v(*a) - v(*b);
                out("voltage", "V", vv);
                out("current", "A", vv * Complex64::new(0.0, w * c));
            }
            Kind::Ind(l) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(l.p[0]) - v(l.n[0]));
                if l.nw > 1 {
                    out("current 2", "A", xs[br + 1]);
                    out("voltage 2", "V", v(l.p[1]) - v(l.n[1]));
                }
            }
            Kind::V(s) => {
                out("voltage", "V", v(s.p) - v(s.n));
                out("current", "A", -xs[br]);
            }
            Kind::I(s) => out("voltage", "V", v(s.p) - v(s.n)),
            Kind::Voltmeter(m) => out("voltage", "V", v(m.p) - v(m.n)),
            Kind::Ammeter(_) => out("current", "A", xs[br]),
            Kind::Sw(s) => out("voltage Vds", "V", v(s.d) - v(s.s)),
            Kind::Dcm(m) => {
                out("current", "A", xs[br]);
                out("voltage", "V", v(m.p) - v(m.n));
            }
            _ => {}
        }
    }
}

// ----------------------------------------------------------------------------------- element stamps

fn stamp_elem(e: &Elem, st: &mut St, mode: Mode, t: f64, nn: usize) {
    let b = nn - 1 + e.br;
    let rw = St::row;
    match &e.kind {
        Kind::R { a, b: q, r, .. } => st.cond(*a, *q, 1.0 / r.max(R_MIN)),
        Kind::C { a, b: q, c, v0, i0, .. } => {
            if let Mode::Tran { h, be } = mode {
                let (k, hist) = if be { (1.0 / h, 0.0) } else { (2.0 / h, 1.0) };
                let g = k * c;
                st.cond(*a, *q, g);
                // i = g (v − v0) − hist·i0: constant part flows out of a
                let ieq = g * v0 + hist * i0;
                st.inj(*a, ieq);
                st.inj(*q, -ieq);
            }
        }
        Kind::Ind(l) => {
            for w in 0..l.nw {
                let row = b + w;
                st.m(rw(l.p[w]), Some(row), 1.0);
                st.m(rw(l.n[w]), Some(row), -1.0);
                st.m(Some(row), rw(l.p[w]), 1.0);
                st.m(Some(row), rw(l.n[w]), -1.0);
                match mode {
                    Mode::Dc => st.m(Some(row), Some(row), -l.r[w].max(R_MIN)),
                    Mode::Tran { h, be } => {
                        let (k, hist) = if be { (1.0 / h, 0.0) } else { (2.0 / h, 1.0) };
                        let mut rhs = -hist * l.vl0[w];
                        for j in 0..l.nw {
                            let rr = if j == w { l.r[w].max(R_MIN) } else { 0.0 };
                            st.m(Some(row), Some(b + j), -(rr + k * l.l[w][j]));
                            rhs -= k * l.l[w][j] * l.i0[j];
                        }
                        st.rhs(row, rhs);
                    }
                }
            }
        }
        Kind::V(s) => {
            let val = match mode {
                Mode::Dc => s.wave.dc_value(),
                Mode::Tran { .. } => s.last,
            };
            st.m(rw(s.p), Some(b), 1.0);
            st.m(rw(s.n), Some(b), -1.0);
            st.m(Some(b), rw(s.p), 1.0);
            st.m(Some(b), rw(s.n), -1.0);
            st.rhs(b, val);
        }
        Kind::I(s) => {
            let val = match mode {
                Mode::Dc => s.wave.dc_value(),
                Mode::Tran { .. } => s.last,
            };
            st.inj(s.p, val);
            st.inj(s.n, -val);
        }
        Kind::Vcvs { p, n, cp, cn, mu } => {
            st.m(rw(*p), Some(b), 1.0);
            st.m(rw(*n), Some(b), -1.0);
            st.m(Some(b), rw(*p), 1.0);
            st.m(Some(b), rw(*n), -1.0);
            st.m(Some(b), rw(*cp), -mu);
            st.m(Some(b), rw(*cn), *mu);
        }
        Kind::Vccs { p, n, cp, cn, gm } => {
            // current gm·(vcp − vcn) delivered out of p
            st.m(rw(*p), rw(*cp), -gm);
            st.m(rw(*p), rw(*cn), *gm);
            st.m(rw(*n), rw(*cp), *gm);
            st.m(rw(*n), rw(*cn), -gm);
        }
        Kind::Ccvs { p, n, sp, sn, rm } => {
            st.m(rw(*sp), Some(b), 1.0);
            st.m(rw(*sn), Some(b), -1.0);
            st.m(Some(b), rw(*sp), 1.0);
            st.m(Some(b), rw(*sn), -1.0);
            st.m(rw(*p), Some(b + 1), 1.0);
            st.m(rw(*n), Some(b + 1), -1.0);
            st.m(Some(b + 1), rw(*p), 1.0);
            st.m(Some(b + 1), rw(*n), -1.0);
            st.m(Some(b + 1), Some(b), -rm);
        }
        Kind::Cccs { p, n, sp, sn, beta } => {
            st.m(rw(*sp), Some(b), 1.0);
            st.m(rw(*sn), Some(b), -1.0);
            st.m(Some(b), rw(*sp), 1.0);
            st.m(Some(b), rw(*sn), -1.0);
            st.m(rw(*p), Some(b), -beta);
            st.m(rw(*n), Some(b), *beta);
        }
        Kind::Xfmr { p1, n1, p2, n2, ratio } => {
            st.m(rw(*p1), Some(b), 1.0);
            st.m(rw(*n1), Some(b), -1.0);
            st.m(rw(*p2), Some(b), -ratio);
            st.m(rw(*n2), Some(b), *ratio);
            st.m(Some(b), rw(*p1), 1.0);
            st.m(Some(b), rw(*n1), -1.0);
            st.m(Some(b), rw(*p2), -ratio);
            st.m(Some(b), rw(*n2), *ratio);
        }
        Kind::Diode { a, k, is, nvt, vd, id } => {
            let g = is / nvt * (vd / nvt).min(80.0).exp() + GMIN;
            let ieq = id - g * vd;
            st.cond(*a, *k, g);
            st.inj(*a, -ieq);
            st.inj(*k, ieq);
        }
        Kind::Sw(s) => {
            if s.has_tr() {
                match s.spec.kind {
                    SwitchKind::Igbt => {
                        if s.tr_on {
                            let g = 1.0 / s.r_ce;
                            st.cond(s.d, s.s, g);
                            st.inj(s.d, g * s.v_ce0);
                            st.inj(s.s, -g * s.v_ce0);
                        } else {
                            st.cond(s.d, s.s, s.spec.g_off);
                        }
                    }
                    _ => st.cond(s.d, s.s, if s.gate_on { 1.0 / s.r_on } else { s.spec.g_off }),
                }
            }
            if s.spec.diode.is_some() {
                // anode = source, cathode = drain
                if s.d_on {
                    let g = 1.0 / s.rd;
                    st.cond(s.d, s.s, g);
                    st.inj(s.s, g * s.vf);
                    st.inj(s.d, -g * s.vf);
                } else {
                    st.cond(s.d, s.s, s.spec.g_off);
                }
            }
        }
        Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
            st.m(rw(*dcp), Some(b), -duty);
            st.m(rw(*dcn), Some(b), -(1.0 - duty));
            st.m(rw(*out), Some(b), 1.0);
            st.m(Some(b), rw(*out), 1.0);
            st.m(Some(b), rw(*dcp), -duty);
            st.m(Some(b), rw(*dcn), -(1.0 - duty));
        }
        Kind::Dcm(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
            match mode {
                Mode::Dc => {
                    st.m(Some(b), Some(b), -m.ra.max(R_MIN));
                    st.rhs(b, m.k * m.mech.omega);
                }
                Mode::Tran { h, be } => {
                    let (k, hist) = if be { (1.0 / h, 0.0) } else { (2.0 / h, 1.0) };
                    st.m(Some(b), Some(b), -(m.ra.max(R_MIN) + k * m.la));
                    let w = m.mech.predict(t - h, h);
                    st.rhs(b, m.k * w - k * m.la * m.i - hist * m.vl);
                }
            }
        }
        Kind::Ammeter(m) => {
            st.m(rw(m.p), Some(b), 1.0);
            st.m(rw(m.n), Some(b), -1.0);
            st.m(Some(b), rw(m.p), 1.0);
            st.m(Some(b), rw(m.n), -1.0);
        }
        Kind::Pmsm(m) => {
            if let Mode::Tran { .. } = mode {
                stamp_norton(st, m.nodes, m.y, m.ieq);
            }
        }
        Kind::Im(m) => {
            if let Mode::Tran { .. } = mode {
                stamp_norton(st, m.nodes, m.y, m.ieq);
            }
        }
        Kind::Voltmeter(_) | Kind::Zprobe { .. } | Kind::LossSum { .. } => {}
    }
}

/// Three-terminal Norton equivalent: current into the machine at terminal k = Σ Y3[k][j] v_j + i_eq[k].
fn stamp_norton(st: &mut St, nodes: [Node; 3], y: [[f64; 2]; 2], ieq: [f64; 2]) {
    let y3m = y3(y);
    let ie = super::machines::clarke_inv(ieq);
    for k in 0..3 {
        for j in 0..3 {
            st.m(St::row(nodes[k]), St::row(nodes[j]), y3m[k][j]);
        }
        st.inj(nodes[k], -ie[k]);
    }
}

// ----------------------------------------------------------------------------------- outputs

/// Emits (label, unit, value) of an element's channels from its committed state.
pub fn emit(e: &Elem, x: &[f64], nn: usize, t: f64, f: &mut dyn FnMut(&str, &str, f64)) {
    let vol = |n: Node| if n == 0 { 0.0 } else { x.get(n - 1).copied().unwrap_or(0.0) };
    let br = nn - 1 + e.br;
    let cur = |k: usize| x.get(br + k).copied().unwrap_or(0.0);
    match &e.kind {
        Kind::R { a, b, r, heat, .. } => {
            let v = vol(*a) - vol(*b);
            f("voltage", "V", v);
            f("current", "A", v / r.max(R_MIN));
            f("power", "W", v * v / r.max(R_MIN));
            if let Some(h) = heat {
                f("resistance", "Ω", *r);
                f("temperature", "°C", h.t);
                f("heat energy", "J", h.e);
            }
        }
        Kind::C { a, b, c, i, .. } => {
            let v = vol(*a) - vol(*b);
            f("voltage", "V", v);
            f("current", "A", *i);
            f("energy", "J", 0.5 * c * v * v);
        }
        Kind::Ind(l) => {
            f("current", "A", cur(0));
            f("voltage", "V", vol(l.p[0]) - vol(l.n[0]));
            if l.nw > 1 {
                f("current 2", "A", cur(1));
                f("voltage 2", "V", vol(l.p[1]) - vol(l.n[1]));
            }
            let (i1, i2) = (cur(0), if l.nw > 1 { cur(1) } else { 0.0 });
            f("energy", "J", 0.5 * (l.l[0][0] * i1 * i1 + 2.0 * l.l[0][1] * i1 * i2 + l.l[1][1] * i2 * i2));
            if let Some(h) = &l.heat {
                f("winding resistance", "Ω", l.r[0]);
                f("winding temperature", "°C", h.t);
                f("winding loss", "W", h.p);
            }
        }
        Kind::V(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", -cur(0));
            f("power delivered", "W", -cur(0) * (vol(s.p) - vol(s.n)));
        }
        Kind::I(s) => {
            f("voltage", "V", vol(s.p) - vol(s.n));
            f("current", "A", s.wave.eval(t));
        }
        Kind::Vcvs { p, n, .. } | Kind::Ccvs { p, n, .. } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", -cur(if matches!(e.kind, Kind::Ccvs { .. }) { 1 } else { 0 }));
        }
        Kind::Vccs { p, n, cp, cn, gm } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", gm * (vol(*cp) - vol(*cn)));
        }
        Kind::Cccs { p, n, beta, .. } => {
            f("voltage", "V", vol(*p) - vol(*n));
            f("current", "A", beta * cur(0));
        }
        Kind::Xfmr { p1, n1, p2, n2, .. } => {
            f("primary voltage", "V", vol(*p1) - vol(*n1));
            f("secondary voltage", "V", vol(*p2) - vol(*n2));
            f("primary current", "A", cur(0));
        }
        Kind::Diode { a, k, id, .. } => {
            f("voltage", "V", vol(*a) - vol(*k));
            f("current", "A", *id);
        }
        Kind::Sw(s) => {
            f("voltage Vds", "V", s.v_ds);
            f("current", "A", s.i_tr - s.i_d);
            if s.spec.kind != SwitchKind::Ideal {
                f("junction temperature", "°C", s.tj);
                let tt = t.max(1e-12);
                let sw = s.e_on + s.e_off + s.e_rr;
                if !e.detail {
                    f("total loss (average)", "W", (sw + s.e_cond) / tt);
                    return;
                }
                f("conduction loss", "W", s.p_cond);
                f("switching loss (average)", "W", sw / tt);
                f("total loss (average)", "W", (sw + s.e_cond) / tt);
                f("turn-on energy", "J", s.e_on);
                f("turn-off energy", "J", s.e_off);
                f("recovery energy", "J", s.e_rr);
                f("conduction energy", "J", s.e_cond);
            }
        }
        Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
            f("duty", "-", *duty);
            f("output voltage", "V", vol(*out) - vol(*dcn));
            f("output current", "A", -cur(0));
            f("DC link voltage", "V", vol(*dcp) - vol(*dcn));
        }
        Kind::Pmsm(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("id", "A", m.idq[0]);
            f("iq", "A", m.idq[1]);
            f("current a", "A", m.iabc[0]);
            f("current b", "A", m.iabc[1]);
            f("current c", "A", m.iabc[2]);
            f("current amplitude", "A", m.idq[0].hypot(m.idq[1]));
            f("electrical power", "W", m.p_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.rs);
            }
            f("phase voltage a", "V", m.vabc[0] - (m.vabc[0] + m.vabc[1] + m.vabc[2]) / 3.0);
        }
        Kind::Im(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("current a", "A", m.iabc[0]);
            f("current b", "A", m.iabc[1]);
            f("current c", "A", m.iabc[2]);
            f("current amplitude", "A", m.iab[0].hypot(m.iab[1]));
            f("rotor flux", "Wb", m.psi_r());
            f("stator flux", "Wb", m.x[0].hypot(m.x[1]));
            f("electrical power", "W", m.p_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.rs);
            }
        }
        Kind::Dcm(m) => {
            f("speed", "rad/s", m.mech.omega);
            f("speed (rpm)", "rpm", m.mech.omega * 30.0 / std::f64::consts::PI);
            f("angle", "rad", m.mech.theta);
            f("electromagnetic torque", "N·m", m.te);
            f("load torque", "N·m", m.mech.load_torque(t));
            f("armature current", "A", m.i);
            f("armature voltage", "V", m.v);
            f("back EMF", "V", m.k * m.mech.omega);
            f("electrical power", "W", m.p_el);
            f("mechanical power", "W", m.te * m.mech.omega);
            f("copper loss", "W", m.p_cu);
            if let Some(h) = &m.heat {
                f("winding temperature", "°C", h.t);
                f("winding resistance", "Ω", m.ra);
            }
        }
        Kind::Voltmeter(m) => {
            f("voltage", "V", m.val);
            f("RMS (running)", "V", (m.acc2 / t.max(1e-12)).sqrt());
            f("mean (running)", "V", m.acc / t.max(1e-12));
        }
        Kind::Ammeter(m) => {
            f("current", "A", m.val);
            f("RMS (running)", "A", (m.acc2 / t.max(1e-12)).sqrt());
            f("mean (running)", "A", m.acc / t.max(1e-12));
            f("power (V·I to ground)", "W", m.pw);
            f("average power", "W", m.e / t.max(1e-12));
            f("energy", "J", m.e);
        }
        Kind::Zprobe { .. } => {}
        Kind::LossSum { .. } => {
            f("conduction loss (average)", "W", 0.0);
            f("switching loss (average)", "W", 0.0);
            f("total loss (average)", "W", 0.0);
            f("peak junction temperature", "°C", 0.0);
        }
    }
}

//! Visualization data of the electrical circuit and of the electric machines: schematic layout on
//! the model map (component glyph geometry, wires along the connections) with per-frame node
//! voltages, wire currents and device states (Circuit view), AC phasors of a frequency sweep, and
//! machine states, space vectors and operating limits (Motor view).
//!
//! Wire currents follow from the element currents by Kirchhoff's current law over a spanning
//! tree of the wires of every net (wires closing loops carry none), so the dots moving along the
//! wires show how the charge flows through the schematic.

use super::control::CtrlKind;
use super::engine::{Circuit, Elem, GMIN, Gate, Kind};
use super::link::{Nets, Runtime};
use crate::comp_def::Domain;
use crate::library;
use crate::model::{Project, Value, fmt_num};
use crate::params::P;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn fin(x: f64) -> f32 {
    if x.is_finite() { x as f32 } else { 0.0 }
}

/// Metadata for one multi-bit digital bus in [`LogicVizMeta`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LogicBusMeta {
    pub name: String,
    pub comp: String,
    pub bits: Vec<String>,
    #[serde(default)]
    pub radix: String,
}

/// Recorded setup/hold timing violation summary for [`LogicVizMeta`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LogicViolationMeta {
    pub comp: String,
    pub kind: String,
    pub t: f64,
    pub count: u64,
}

/// Logic-analyzer / mixed-signal metadata stored alongside [`CircuitViz`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LogicVizMeta {
    pub vdd: f64,
    pub vss: f64,
    pub vil_frac: f64,
    pub vih_frac: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub buses: Vec<LogicBusMeta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<LogicViolationMeta>,
}

/// Everything the Circuit and Motor views need of a result.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CircuitViz {
    pub layout: CircuitLayout,
    /// per result frame (aligned with the case's `time`)
    pub frames: Vec<CircFrame>,
    /// per frequency of the AC sweep (Steady State study)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ac: Vec<AcFrame>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub machines: Vec<MotorGeo>,
    /// per result frame: state of every machine (aligned with `frames`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub motor_frames: Vec<MotorFrame>,
    /// optional logic-analyzer threshold, bus, and timing-violation metadata
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logic_meta: Option<LogicVizMeta>,
    /// DC Sweep: primary swept parameter name, unit, and secondary slice description (if 2D sweep)
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sweep_name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sweep_unit: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sweep_secondary: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CircuitLayout {
    pub comps: Vec<CircGeo>,
    pub wires: Vec<WireGeo>,
    /// number of circuit nodes (0 = ground)
    pub n_nodes: usize,
    pub lo: [f32; 2],
    pub hi: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CircGeo {
    pub name: String,
    pub kind: String,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub pins: Vec<PinGeo>,
    /// parameter text drawn next to the glyph ("1 kΩ", "10 µF", "50 Hz sine")
    pub label: String,
    /// index into [`CircuitViz::machines`] of an electric machine
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<usize>,
    /// waveform of a source: "dc", "sine", "pulse", "pwm", "fn"
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub wave: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PinGeo {
    pub name: String,
    pub pos: [f32; 2],
    /// outward direction of the side the pin sits on
    pub dir: [f32; 2],
    /// circuit node of an electrical pin, -1 for a signal pin
    pub node: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WireGeo {
    pub pts: Vec<[f32; 2]>,
    /// circuit node (voltage) of an electrical wire, -1 for a signal wire
    pub node: i32,
    /// (component, pin) of both ends
    pub a: (usize, usize),
    pub b: (usize, usize),
}

/// State of a component at one frame.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CompSt {
    /// voltage across the main terminals [V]
    pub v: f32,
    /// current into the first main terminal and through the component [A]
    pub i: f32,
    /// power absorbed [W] (negative: delivers)
    pub p: f32,
    /// switches / diodes: 0 off, 1 conducting through the channel, 2 through the diode, 3 both
    pub on: u8,
    /// temperature [°C] of a component with a thermal model
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp: Option<f32>,
    /// kind specific values: converter legs (duty, high-side on, low-side on) each; machines
    /// (speed [rad/s], angle [rad], torque); controllers (references and signals)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub x: Vec<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CircFrame {
    pub t: f64,
    /// node voltages [V] (index 0 = ground)
    pub v: Vec<f32>,
    /// wire currents [A] from end a to end b
    pub w: Vec<f32>,
    pub c: Vec<CompSt>,
}

/// AC steady state at one frequency: complex amplitudes (re, im) of the node voltages, wire
/// currents and component voltage / current.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AcFrame {
    pub f: f64,
    pub v: Vec<[f32; 2]>,
    pub w: Vec<[f32; 2]>,
    /// per component: voltage and current phasors
    pub c: Vec<[[f32; 2]; 2]>,
}

// ----------------------------------------------------------------------------------- machines

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MotorGeo {
    pub comp: String,
    /// "pmsm", "im" or "dcm"
    pub kind: String,
    pub pp: f64,
    pub rs: f64,
    pub ld: f64,
    pub lq: f64,
    /// PM flux (PMSM), magnetizing inductance (IM) or the torque constant (DC)
    pub psif: f64,
    pub rr: f64,
    pub lsgm: f64,
    pub lm: f64,
    pub la: f64,
    pub j: f64,
    /// controller driving the machine ("FOC", "V/Hz", "DC drive", "")
    pub ctrl: String,
    pub ctrl_comp: String,
    /// current limit of the controller [A] (0: none)
    pub i_max: f64,
    pub vdc: f64,
    /// torque limit over the mechanical speed: (speed [rad/s], torque limit [N·m])
    pub limit: Vec<[f32; 2]>,
    pub limit_label: String,
    /// number of inverter legs of the drive (0 for a machine without controller)
    pub n_legs: usize,
    /// the machine drives a Chrono shaft
    pub coupled: bool,
}

/// State of one machine at a frame.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MState {
    /// mechanical angle [rad] and speed [rad/s]
    pub th: f32,
    pub w: f32,
    /// electrical angle [rad] (rotor flux angle for the induction machine)
    pub th_e: f32,
    pub te: f32,
    pub tl: f32,
    pub iabc: [f32; 3],
    pub vabc: [f32; 3],
    /// currents and voltages in the rotor (dq) frame; DC machine: armature current / voltage in [0]
    pub idq: [f32; 2],
    pub vdq: [f32; 2],
    /// current in the stator frame (alpha, beta)
    pub iab: [f32; 2],
    /// flux linkage in the dq frame (PMSM) or the stator frame (IM: stator flux)
    pub psi: [f32; 2],
    /// rotor flux of the induction machine (stator frame)
    pub psir: [f32; 2],
    /// controller references (id, iq), speed [rad/s], torque
    pub idq_ref: [f32; 2],
    pub w_ref: f32,
    pub t_ref: f32,
    /// inverter duty ratios of the drive and the DC link voltage
    pub duty: [f32; 3],
    pub vdc: f32,
    pub p_el: f32,
    pub p_mech: f32,
    pub p_cu: f32,
    pub temp: Option<f32>,
    /// V/Hz controller: stator frequency [Hz]
    pub f_s: f32,
    /// controller limitation at the last sample: modulation index, unlimited voltage demand per voltage limit
    /// (≥ 1: voltage limited), current limit reached (0 / 1)
    #[serde(default)]
    pub m_idx: f32,
    #[serde(default)]
    pub v_ratio: f32,
    #[serde(default)]
    pub i_lim: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MotorFrame {
    pub m: Vec<MState>,
}

// ----------------------------------------------------------------------------------- helpers

fn si(v: f64, unit: &str) -> String {
    let a = v.abs();
    let (s, p) = if a == 0.0 {
        (v, "")
    } else if a >= 1e9 {
        (v * 1e-9, "G")
    } else if a >= 1e6 {
        (v * 1e-6, "M")
    } else if a >= 1e3 {
        (v * 1e-3, "k")
    } else if a >= 1.0 {
        (v, "")
    } else if a >= 1e-3 {
        (v * 1e3, "m")
    } else if a >= 1e-6 {
        (v * 1e6, "µ")
    } else if a >= 1e-9 {
        (v * 1e9, "n")
    } else {
        (v * 1e12, "p")
    };
    format!("{}{p}{unit}", fmt_num((s * 1000.0).round() / 1000.0))
}

/// Orthogonal wire between two interfaces: each leaves along its outward direction, the elbows are
/// chosen so that neither end is approached from inside its component.
pub fn route(a: [f32; 2], da: [f32; 2], b: [f32; 2], db: [f32; 2]) -> Vec<[f32; 2]> {
    let stub = 14.0f32;
    let sa = [a[0] + da[0] * stub, a[1] + da[1] * stub];
    let sb = [b[0] + db[0] * stub, b[1] + db[1] * stub];
    let dot = |p: [f32; 2], q: [f32; 2], d: [f32; 2]| (p[0] - q[0]) * d[0] + (p[1] - q[1]) * d[1];
    let len = |v: &[[f32; 2]]| v.windows(2).map(|w| (w[1][0] - w[0][0]).abs() + (w[1][1] - w[0][1]).abs()).sum::<f32>();
    let mut cands: Vec<Vec<[f32; 2]>> = vec![];
    if (sa[0] - sb[0]).abs() < 0.5 || (sa[1] - sb[1]).abs() < 0.5 {
        cands.push(vec![a, sa, sb, b]);
    }
    for c in [[sa[0], sb[1]], [sb[0], sa[1]]] {
        cands.push(vec![a, sa, c, sb, b]);
    }
    let mx = 0.5 * (sa[0] + sb[0]);
    let my = 0.5 * (sa[1] + sb[1]);
    cands.push(vec![a, sa, [mx, sa[1]], [mx, sb[1]], sb, b]);
    cands.push(vec![a, sa, [sa[0], my], [sb[0], my], sb, b]);
    let mut best: Option<(f32, Vec<[f32; 2]>)> = None;
    for c in cands {
        let n = c.len();
        let first = c[2];
        let last = c[n - 3];
        let mut cost = len(&c);
        if first != sa && dot(first, a, da) < stub - 0.1 {
            cost += 1000.0;
        }
        if last != sb && dot(last, b, db) < stub - 0.1 {
            cost += 1000.0;
        }
        if best.as_ref().is_none_or(|x| cost < x.0) {
            best = Some((cost, c));
        }
    }
    let mut pts = best.map(|x| x.1).unwrap_or_else(|| vec![a, b]);
    pts.dedup_by(|p, q| (p[0] - q[0]).abs() < 1e-3 && (p[1] - q[1]).abs() < 1e-3);
    // merge collinear points
    let mut out: Vec<[f32; 2]> = vec![];
    for p in pts {
        while out.len() >= 2 {
            let (q, r) = (out[out.len() - 2], out[out.len() - 1]);
            let col = ((r[0] - q[0]) * (p[1] - r[1]) - (r[1] - q[1]) * (p[0] - r[0])).abs() < 1e-3;
            if col {
                out.pop();
            } else {
                break;
            }
        }
        out.push(p);
    }
    out
}

/// Primary terminal pair of a component (voltage / current of the glyph).
fn main_pins(kind: &str) -> (&'static str, &'static str) {
    match kind {
        "el_switch" | "el_mosfet" | "el_nmos" | "el_pmos" => ("d", "s"),
        "el_igbt" | "el_npn" | "el_pnp" => ("c", "e"),
        "el_half_bridge" | "el_hbridge" | "el_inverter3" => ("dcp", "dcn"),
        "el_pmsm" | "el_induction" => ("a", "b"),
        "el_transformer" | "el_ideal_transformer" | "el_coupled_inductors" => ("p1", "n1"),
        "el_opamp" | "el_comparator" | "el_schmitt" | "el_gate" | "el_clock" => ("out", "vss"),
        "el_dff" | "el_dlatch" => ("q", "vss"),
        "el_pattern" => ("b0", "vss"),
        "el_adc" => ("in", "vref_n"),
        "el_dac" => ("out", "vref_n"),
        "echem_p2d_cell" | "echem_fuel_cell" => ("elec", "n"),
        "voltage_bc" => ("pin", ""),
        "mag_winding" | "mag_mmf" => ("p", "n"),
        _ => ("p", "n"),
    }
}

/// All components participating in the MNA circuit graph (matching `circuit::link::Nets::new`).
fn is_mna_comp(project: &Project, c: &crate::model::Component) -> bool {
    super::is_circuit(&c.kind)
        || c.kind == "voltage_bc"
        || matches!(c.kind.as_str(), "mag_mmf" | "mag_winding")
        || crate::electrochem::comps::is_live_circuit_echem(project, c)
}

const MAX_PASSIVE_HOPS: usize = 4;

fn is_passive_series(kind: &str) -> bool {
    matches!(
        kind,
        "el_resistor"
            | "el_inductor"
            | "el_capacitor"
            | "el_coupled_inductors"
            | "el_switch"
            | "el_transformer"
            | "el_ideal_transformer"
            | "el_ammeter"
            | "el_saturable_inductor"
            | "el_r"
            | "el_l"
            | "el_c"
            | "el_rlc"
    )
}

/// Traverses up to `MAX_PASSIVE_HOPS` passive series components (LC/LCL output filters, switches,
/// transformers, current sensors) over non-ground electrical nets to locate a driving converter
/// (`el_inverter3` / `el_hbridge`) and its bound controller index in `circ.ctrls`.
fn find_ctrl_via_passive_hops(
    project: &Project,
    nets: &Nets,
    circ: &Circuit,
    machine_id: u32,
    start_pins: &[&str],
) -> Option<usize> {
    use std::collections::{HashSet, VecDeque};
    let want_conv = match project.comp(machine_id).map(|c| c.kind.as_str()) {
        Some("el_dc_motor") => "el_hbridge",
        _ => "el_inverter3",
    };
    let mut comps_on_node: HashMap<usize, Vec<(u32, &str)>> = HashMap::new();
    for c in project.components.iter().filter(|c| is_mna_comp(project, c)) {
        for pt in library::interfaces_of(c) {
            if pt.domain != Domain::Electric {
                continue;
            }
            let nd = nets.n(c.id, &pt.name);
            if nd != 0 {
                comps_on_node.entry(nd).or_default().push((c.id, c.kind.as_str()));
            }
        }
    }
    let nodes_of_comp = |cid: u32| -> Vec<usize> {
        let Some(c) = project.comp(cid) else { return vec![] };
        library::interfaces_of(c)
            .into_iter()
            .filter(|pt| pt.domain == Domain::Electric)
            .map(|pt| nets.n(c.id, &pt.name))
            .filter(|&nd| nd != 0)
            .collect()
    };
    let mut visited_nodes: HashSet<usize> = HashSet::new();
    let mut visited_comps: HashSet<u32> = HashSet::new();
    visited_comps.insert(machine_id);
    let mut q: VecDeque<(usize, usize)> = VecDeque::new();
    for pin in start_pins {
        let nd = nets.n(machine_id, pin);
        if nd != 0 && visited_nodes.insert(nd) {
            q.push_back((nd, 0));
        }
    }
    while let Some((nd, depth)) = q.pop_front() {
        if let Some(list) = comps_on_node.get(&nd) {
            for &(cid, kind) in list {
                if cid == machine_id {
                    continue;
                }
                if kind == want_conv {
                    for (ctrl_id, pt) in nets.partners(cid, "cmd") {
                        if pt == "cmd"
                            && let Some(cc) = project.comp(ctrl_id)
                            && let Some(ci) = circ.ctrls.iter().position(|k| k.comp == cc.name)
                        {
                            return Some(ci);
                        }
                    }
                }
                if depth < MAX_PASSIVE_HOPS && is_passive_series(kind) && visited_comps.insert(cid) {
                    for next_nd in nodes_of_comp(cid) {
                        if visited_nodes.insert(next_nd) {
                            q.push_back((next_nd, depth + 1));
                        }
                    }
                }
            }
        }
    }
    None
}

/// (node, current into the element at that node) of every terminal of an element.
fn contribs(e: &Elem, x: &[f64], nn: usize, t: f64) -> Vec<(usize, f64)> {
    let br = nn - 1 + e.br;
    let cur = |k: usize| x.get(br + k).copied().unwrap_or(0.0);
    let vol = |n: usize| if n == 0 { 0.0 } else { x.get(n - 1).copied().unwrap_or(0.0) };
    match &e.kind {
        Kind::R { a, b, r, .. } => {
            let i = (vol(*a) - vol(*b)) / r.max(1e-9);
            vec![(*a, i), (*b, -i)]
        }
        Kind::C { a, b, i, .. } => vec![(*a, *i), (*b, -*i)],
        Kind::Ind(l) => {
            let mut v = vec![(l.p[0], cur(0)), (l.n[0], -cur(0))];
            if l.nw > 1 {
                v.extend([(l.p[1], cur(1)), (l.n[1], -cur(1))]);
            }
            v
        }
        Kind::V(s) => vec![(s.p, cur(0)), (s.n, -cur(0))],
        Kind::I(s) => {
            let i = s.last;
            vec![(s.p, -i), (s.n, i)]
        }
        Kind::Vcvs { p, n, .. } => vec![(*p, cur(0)), (*n, -cur(0))],
        Kind::Vccs { p, n, cp, cn, gm } => {
            let i = gm * (vol(*cp) - vol(*cn));
            vec![(*p, -i), (*n, i)]
        }
        Kind::Ccvs { p, n, sp, sn, .. } => vec![(*sp, cur(0)), (*sn, -cur(0)), (*p, cur(1)), (*n, -cur(1))],
        Kind::Cccs { p, n, sp, sn, beta } => {
            vec![(*sp, cur(0)), (*sn, -cur(0)), (*p, -beta * cur(0)), (*n, beta * cur(0))]
        }
        Kind::Xfmr { p1, n1, p2, n2, ratio } => {
            vec![(*p1, cur(0)), (*n1, -cur(0)), (*p2, -ratio * cur(0)), (*n2, ratio * cur(0))]
        }
        Kind::Diode { a, k, id, .. } => vec![(*a, *id), (*k, -*id)],
        Kind::Sw(s) => {
            let i = s.i_tr - s.i_d;
            vec![(s.d, i), (s.s, -i)]
        }
        Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
            vec![(*dcp, -duty * cur(0)), (*out, cur(0)), (*dcn, -(1.0 - duty) * cur(0))]
        }
        Kind::Pmsm(m) => (0..3).map(|k| (m.nodes[k], m.iabc[k])).collect(),
        Kind::Im(m) => (0..3).map(|k| (m.nodes[k], m.iabc[k])).collect(),
        Kind::Dcm(m) => vec![(m.p, cur(0)), (m.n, -cur(0))],
        Kind::Batt(m) => vec![(m.p, cur(0)), (m.n, -cur(0))],
        Kind::P2dCell(m) => vec![(m.p, cur(0)), (m.n, -cur(0))],
        Kind::FuelCell(m) => vec![(m.p, cur(0)), (m.n, -cur(0))],
        Kind::Tec(m) => vec![(m.p, cur(0)), (m.n, -cur(0))],
        Kind::Pv(c) => vec![(c.p, -c.i), (c.n, c.i)],
        Kind::Ammeter(m) => vec![(m.p, cur(0)), (m.n, -cur(0))],
        Kind::Mosfet(m) => (0..4).map(|k| (m.nodes[k], m.i_term[k])).collect(),
        Kind::Bjt(b) => (0..3).map(|k| (b.nodes[k], b.i_term[k])).collect(),
        Kind::Shockley(s) => vec![(s.a, s.i_tot), (s.k, -s.i_tot)],
        Kind::SatInd(s) => vec![(s.p, cur(0)), (s.n, -cur(0))],
        Kind::Solenoid(s) => vec![(s.p, cur(0)), (s.n, -cur(0))],
        Kind::MagPort { p, n, .. } => vec![(*p, cur(0)), (*n, -cur(0))],
        Kind::OpAmp(o) => {
            let i_in = (vol(o.inp) - vol(o.inm)) / o.params.rin.max(1e-9);
            vec![(o.inp, i_in), (o.inm, -i_in), (o.out, -o.i_out)]
        }
        Kind::Comparator(c) => {
            let i_in = (vol(c.inp) - vol(c.inm)) / c.rin.max(1e-9);
            vec![(c.inp, i_in), (c.inm, -i_in), (c.out, -c.i_out)]
        }
        Kind::Schmitt(s) => {
            let vdd = if s.rail_powered { vol(s.vdd) } else { s.vdd_nom };
            let vss = if s.rail_powered { vol(s.vss) } else { s.vss_nom };
            let dv = vdd - vss;
            let g_on = 1.0 / s.rout.max(1e-9);
            let gp = if dv <= 1e-6 { s.g_off } else { s.s * g_on + s.g_off };
            let gn = if dv <= 1e-6 { s.g_off } else { (1.0 - s.s) * g_on + s.g_off };
            let vo = vol(s.out);
            let i_out = gp * (vdd - vo) - gn * (vo - vss);
            vec![(s.out, -i_out)]
        }
        Kind::Gate(g) => {
            let vdd = if g.internal_rails { g.vdd_nom } else { vol(g.vdd) };
            let vss = if g.internal_rails { g.vss_nom } else { vol(g.vss) };
            let dv = vdd - vss;
            let (gp, gn) = g.output_conductances(dv);
            let vo = vol(g.out);
            let ip = gp * (vdd - vo);
            let in_ = gn * (vo - vss);
            if g.internal_rails {
                vec![(g.out, -(ip - in_))]
            } else {
                vec![(g.vdd, ip), (g.vss, -in_), (g.out, -(ip - in_))]
            }
        }
        Kind::Dff(d) => {
            let vdd = if d.internal_rails { d.vdd_nom } else { vol(d.vdd) };
            let vss = if d.internal_rails { d.vss_nom } else { vol(d.vss) };
            let dv = vdd - vss;
            let g_on = 1.0 / d.rout.max(1e-9);
            let mut cs = vec![];
            for (&pin, &s) in [d.q, d.qn].iter().zip(&[d.s_q, 1.0 - d.s_q]) {
                if pin != 0 {
                    let (gp, gn) =
                        if dv <= 1e-6 { (d.g_off, d.g_off) } else { (s * g_on + d.g_off, (1.0 - s) * g_on + d.g_off) };
                    let vo = vol(pin);
                    cs.push((pin, -(gp * (vdd - vo) - gn * (vo - vss))));
                }
            }
            cs
        }
        Kind::DLatch(l) => {
            let vdd = if l.internal_rails { l.vdd_nom } else { vol(l.vdd) };
            let vss = if l.internal_rails { l.vss_nom } else { vol(l.vss) };
            let dv = vdd - vss;
            let g_on = 1.0 / l.rout.max(1e-9);
            let mut cs = vec![];
            for (&pin, &s) in [l.q, l.qn].iter().zip(&[l.s_q, 1.0 - l.s_q]) {
                if pin != 0 {
                    let (gp, gn) =
                        if dv <= 1e-6 { (l.g_off, l.g_off) } else { (s * g_on + l.g_off, (1.0 - s) * g_on + l.g_off) };
                    let vo = vol(pin);
                    cs.push((pin, -(gp * (vdd - vo) - gn * (vo - vss))));
                }
            }
            cs
        }
        Kind::Clock(c) => {
            let i = (vol(c.out) - vol(c.vss) - c.eval(t)) / c.rout.max(1e-9);
            vec![(c.out, i), (c.vss, -i)]
        }
        Kind::Pattern(p) => {
            let v_pins = p.eval_pins(t);
            let vs = vol(p.vss);
            let mut cs = vec![];
            let mut i_vss = 0.0;
            for b in 0..p.width.min(8) {
                if p.pins[b] != 0 {
                    let i = (vol(p.pins[b]) - vs - v_pins[b]) / p.rout.max(1e-9);
                    cs.push((p.pins[b], i));
                    i_vss -= i;
                }
            }
            cs.push((p.vss, i_vss));
            cs
        }
        Kind::Adc(a) => {
            let mut cs = vec![];
            let vn = vol(a.vref_n);
            for b in 0..(a.bits as usize).min(12) {
                if a.bit_pins[b] != 0 {
                    let vt = a.v_lo + a.s_bits[b] * (a.v_hi - a.v_lo);
                    let i = (vol(a.bit_pins[b]) - vn - vt) / a.rout.max(1e-9);
                    cs.push((a.bit_pins[b], i));
                }
            }
            cs
        }
        Kind::Dac(d) => vec![(d.out, -d.i_out), (d.vref_n, d.i_out)],
        Kind::Voltmeter(_) | Kind::Zprobe { .. } | Kind::LossSum { .. } | Kind::ConvHeat(_) => vec![],
        Kind::PiezoPort(mp) => {
            let i_em = mp.ratio * mp.v_bar;
            vec![(mp.p, i_em), (mp.n, -i_em)]
        }
    }
}

/// Complex counterpart of [`contribs`] for the AC solution (the elements of the sweep).
fn ac_contribs(
    c: &Circuit,
    e: &Elem,
    xs: &[Complex64],
    f: f64,
    inject: Option<(usize, usize)>,
) -> Vec<(usize, Complex64)> {
    let nn = c.n_nodes;
    let w = std::f64::consts::TAU * f;
    let br = nn - 1 + e.br;
    let v = |n: usize| if n == 0 { Complex64::new(0.0, 0.0) } else { xs[n - 1] };
    let z = Complex64::new(0.0, 0.0);
    match &e.kind {
        Kind::R { a, b, r, .. } => {
            let i = (v(*a) - v(*b)) / r.max(1e-9);
            vec![(*a, i), (*b, -i)]
        }
        Kind::C { a, b, c, esr, .. } => {
            let y = if *esr > 0.0 {
                Complex64::new(0.0, w * c) / Complex64::new(1.0, w * c * esr)
            } else {
                Complex64::new(0.0, w * c)
            };
            let i = (v(*a) - v(*b)) * y;
            vec![(*a, i), (*b, -i)]
        }
        Kind::Ind(l) => {
            let mut o = vec![(l.p[0], xs[br]), (l.n[0], -xs[br])];
            if l.r_core > 0.0 {
                let ic = (v(l.p[0]) - v(l.n[0])) / l.r_core;
                o.extend([(l.p[0], ic), (l.n[0], -ic)]);
            }
            if l.nw > 1 {
                o.extend([(l.p[1], xs[br + 1]), (l.n[1], -xs[br + 1])]);
            }
            o
        }
        Kind::V(s) => vec![(s.p, xs[br]), (s.n, -xs[br])],
        Kind::Vcvs { p, n, .. } => vec![(*p, xs[br]), (*n, -xs[br])],
        Kind::Xfmr { p1, n1, p2, n2, ratio } => {
            vec![(*p1, xs[br]), (*n1, -xs[br]), (*p2, -xs[br] * *ratio), (*n2, xs[br] * *ratio)]
        }
        Kind::Dcm(m) => vec![(m.p, xs[br]), (m.n, -xs[br])],
        Kind::Batt(m) => vec![(m.p, xs[br]), (m.n, -xs[br])],
        Kind::P2dCell(m) => vec![(m.p, xs[br]), (m.n, -xs[br])],
        Kind::FuelCell(m) => vec![(m.p, xs[br]), (m.n, -xs[br])],
        Kind::Tec(m) => vec![(m.p, xs[br]), (m.n, -xs[br])],
        Kind::Ammeter(m) => vec![(m.p, xs[br]), (m.n, -xs[br])],
        Kind::I(s) => {
            let i = Complex64::from_polar(s.ac_mag, s.ac_phase.to_radians());
            vec![(s.p, -i), (s.n, i)]
        }
        Kind::Vccs { p, n, cp, cn, gm } => {
            let i = (v(*cp) - v(*cn)) * *gm;
            vec![(*p, -i), (*n, i)]
        }
        Kind::Ccvs { p, n, sp, sn, .. } => vec![(*sp, xs[br]), (*sn, -xs[br]), (*p, xs[br + 1]), (*n, -xs[br + 1])],
        Kind::Cccs { p, n, sp, sn, beta } => {
            vec![(*sp, xs[br]), (*sn, -xs[br]), (*p, -xs[br] * *beta), (*n, xs[br] * *beta)]
        }
        // small-signal conductance of the operating point (Shockley diode, switch states, solar cell)
        Kind::Diode { a, k, is, nvt, vd, .. } => {
            let i = (v(*a) - v(*k)) * (is / nvt * (vd / nvt).min(80.0).exp() + GMIN);
            vec![(*a, i), (*k, -i)]
        }
        Kind::Sw(s) => {
            let i = (v(s.d) - v(s.s)) * s.ac_conductance();
            vec![(s.d, i), (s.s, -i)]
        }
        Kind::AvgLeg { dcp, dcn, out, duty, .. } => {
            vec![(*dcp, -xs[br] * *duty), (*out, xs[br]), (*dcn, -xs[br] * (1.0 - *duty))]
        }
        Kind::Pv(c) => {
            let i = (v(c.p) - v(c.n)) * (-c.g_op).max(0.0);
            vec![(c.p, i), (c.n, -i)]
        }
        Kind::Mosfet(m) => {
            let y = m.ac_admittance(w);
            let vs = [v(m.nodes[0]), v(m.nodes[1]), v(m.nodes[2]), v(m.nodes[3])];
            (0..4)
                .map(|r| {
                    let i = (0..4).fold(z, |acc, c| acc + y[r][c] * vs[c]);
                    (m.nodes[r], i)
                })
                .collect()
        }
        Kind::Bjt(b) => {
            let y = b.ac_admittance_intrinsic(w);
            let vs = [v(b.int_nodes[0]), v(b.int_nodes[1]), v(b.int_nodes[2])];
            (0..3)
                .map(|r| {
                    let i = (0..3).fold(z, |acc, c| acc + y[r][c] * vs[c]);
                    (b.nodes[r], i)
                })
                .collect()
        }
        Kind::Shockley(s) => {
            let i = (v(s.a) - v(s.k)) * s.ac_admittance(w);
            vec![(s.a, i), (s.k, -i)]
        }
        Kind::OpAmp(o) => {
            let (i_in, i_out_into) = o.ac_currents(v(o.inp), v(o.inm), v(o.out), v(o.vdd), v(o.vss), xs[br], w);
            vec![(o.inp, i_in), (o.inm, -i_in), (o.out, i_out_into)]
        }
        Kind::Zprobe { p, n } if inject == Some((*p, *n)) => {
            // Test injection adds +1 A into node `p` and -1 A into node `n` -> -1 A into probe at `p`, +1 A at `n`.
            vec![(*p, Complex64::new(-1.0, 0.0)), (*n, Complex64::new(1.0, 0.0))]
        }
        Kind::SatInd(s) => vec![(s.p, xs[br]), (s.n, -xs[br])],
        Kind::Solenoid(s) => vec![(s.p, xs[br]), (s.n, -xs[br])],
        Kind::MagPort { p, n, .. } => vec![(*p, xs[br]), (*n, -xs[br])],
        _ => vec![(0, z)],
    }
}

// ----------------------------------------------------------------------------------- recorder

struct CompRec {
    name: String,
    kind: String,
    /// electrical pins: (name, node, index into the pin table)
    pins: Vec<(String, usize, usize)>,
    elems: Vec<usize>,
    main: (usize, usize),
}

/// Records the frames of a run; `finish` yields the visualization data.
pub struct Recorder {
    viz: CircuitViz,
    comps: Vec<CompRec>,
    /// pin table: (component index, pin index within the component)
    pin_tab: Vec<(usize, usize)>,
    /// tree structure per wire: DFS order of pins, parent pin and parent wire (+ orientation)
    order: Vec<usize>,
    parent: Vec<Option<(usize, usize, bool)>>,
    /// electrical wire → (pin a, pin b), index in the layout
    ewires: Vec<(usize, usize, usize)>,
    motors: Vec<MotorRec>,
}

struct MotorRec {
    elem: usize,
    ctrl: Option<usize>,
}

impl Recorder {
    pub fn new(project: &Project, rt: &Runtime, case: usize) -> Recorder {
        let nets = Nets::new(project);
        let circ = &rt.circuit;
        let mut elems_of: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, e) in circ.elems.iter().enumerate() {
            elems_of.entry(e.comp.as_str()).or_default().push(i);
        }
        let mut layout = CircuitLayout { n_nodes: circ.n_nodes, ..Default::default() };
        let mut comps: Vec<CompRec> = vec![];
        let mut pin_tab: Vec<(usize, usize)> = vec![];
        // (component, index in the geometry pin list, pin table index of an electrical pin)
        let mut pin_of: HashMap<(u32, String), (usize, usize, Option<usize>)> = HashMap::new();
        let mut interface_geo: HashMap<(u32, String), ([f32; 2], [f32; 2])> = HashMap::new();
        let mut machines: Vec<MotorGeo> = vec![];
        let mut motors: Vec<MotorRec> = vec![];
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        let mut has_logic = false;
        let mut buses: Vec<LogicBusMeta> = vec![];
        for c in project.components.iter().filter(|c| is_mna_comp(project, c)) {
            if matches!(
                c.kind.as_str(),
                "el_gate"
                    | "el_dff"
                    | "el_dlatch"
                    | "el_clock"
                    | "el_pattern"
                    | "el_adc"
                    | "el_dac"
                    | "el_schmitt"
                    | "el_comparator"
            ) {
                has_logic = true;
            }
            if matches!(c.kind.as_str(), "el_pattern" | "el_adc" | "el_dac") {
                let p = P { comp: c, project, case };
                let width = match c.kind.as_str() {
                    "el_pattern" => p.int("width").unwrap_or(4).clamp(1, 8) as usize,
                    _ => p.int("bits").unwrap_or(8).clamp(1, 32) as usize,
                };
                if width > 1 {
                    buses.push(LogicBusMeta {
                        name: format!("{}.bus", c.name),
                        comp: c.name.clone(),
                        bits: (0..width).map(|b| format!("b{b}")).collect(),
                        radix: "hex".into(),
                    });
                }
            }
            let pts = library::interface_points(c);
            let size = library::map_size(c);
            let mut pins = vec![];
            let mut rec_pins = vec![];
            for (pd, pos, dir) in &pts {
                if !matches!(pd.domain, Domain::Electric | Domain::Signal) {
                    continue;
                }
                let node = if pd.domain == Domain::Electric { nets.n(c.id, &pd.name) as i32 } else { -1 };
                interface_geo.insert((c.id, pd.name.clone()), (*pos, *dir));
                let gi = comps.len();
                if pd.domain == Domain::Electric {
                    pin_tab.push((gi, rec_pins.len()));
                    pin_of.insert((c.id, pd.name.clone()), (gi, pins.len(), Some(pin_tab.len() - 1)));
                    rec_pins.push((pd.name.clone(), node as usize, pin_tab.len() - 1));
                } else {
                    pin_of.insert((c.id, pd.name.clone()), (gi, pins.len(), None));
                }
                pins.push(PinGeo { name: pd.name.clone(), pos: *pos, dir: *dir, node });
            }
            if pins.is_empty() && c.kind != "el_ground" {
                continue;
            }
            let (ma, mb) = main_pins(&c.kind);
            let find = |n: &str| rec_pins.iter().position(|p| p.0 == n).unwrap_or(usize::MAX);
            let main = (find(ma), find(mb));
            let p = P { comp: c, project, case };
            let label = label_of(c, &p);
            let wave = match c.kind.as_str() {
                "el_vsource" | "el_isource" => match p.choice("wave").as_str() {
                    "Sine" => "sine",
                    "Pulse" => "pulse",
                    "Function" => "fn",
                    _ => "dc",
                },
                "el_pwm" => "pwm",
                _ => "",
            }
            .to_string();
            let mi = if matches!(c.kind.as_str(), "el_pmsm" | "el_induction" | "el_dc_motor") {
                let elem = elems_of.get(c.name.as_str()).and_then(|v| v.first().copied());
                elem.map(|e| {
                    let ctrl = circ.ctrls.iter().position(|k| k.machine == Some(e)).or_else(|| {
                        let pins: &[&str] = if c.kind == "el_dc_motor" { &["p", "n"] } else { &["a", "b", "c"] };
                        find_ctrl_via_passive_hops(project, &nets, circ, c.id, pins)
                    });
                    machines.push(machine_geo(project, rt, c, e, ctrl));
                    motors.push(MotorRec { elem: e, ctrl });
                    machines.len() - 1
                })
            } else {
                None
            };
            lo[0] = lo[0].min(c.pos[0] - 0.5 * size[0]);
            lo[1] = lo[1].min(c.pos[1] - 0.5 * size[1]);
            hi[0] = hi[0].max(c.pos[0] + 0.5 * size[0]);
            hi[1] = hi[1].max(c.pos[1] + 0.5 * size[1]);
            layout.comps.push(CircGeo {
                name: c.name.clone(),
                kind: c.kind.clone(),
                pos: c.pos,
                size,
                pins,
                label,
                machine: mi,
                wave,
            });
            comps.push(CompRec {
                name: c.name.clone(),
                kind: c.kind.clone(),
                pins: rec_pins,
                elems: elems_of.get(c.name.as_str()).cloned().unwrap_or_default(),
                main,
            });
        }
        // wires along the connections
        let map_paths = crate::layout_flow::conn_paths(project);
        let mut ewires: Vec<(usize, usize, usize)> = vec![];
        for (ci, con) in project.connections.iter().enumerate() {
            let ka = (con.a.comp, con.a.interface.clone());
            let kb = (con.b.comp, con.b.interface.clone());
            let (Some(&(ca, ga, ta)), Some(&(cb, gb, tb))) = (pin_of.get(&ka), pin_of.get(&kb)) else { continue };
            let (Some(&(posa, dira)), Some(&(posb, dirb))) = (interface_geo.get(&ka), interface_geo.get(&kb)) else {
                continue;
            };
            let pts = if (con.auto_sides || con.ends.is_some())
                && let Some((mp, _, _)) = map_paths.get(ci).and_then(|o| o.as_ref())
                && mp.len() >= 2
            {
                mp.clone()
            } else if con.pts.is_empty() {
                route(posa, dira, posb, dirb)
            } else {
                let mut p = vec![posa];
                p.extend(con.pts.iter().copied());
                p.push(posb);
                p
            };
            for q in &pts {
                lo[0] = lo[0].min(q[0]);
                lo[1] = lo[1].min(q[1]);
                hi[0] = hi[0].max(q[0]);
                hi[1] = hi[1].max(q[1]);
            }
            let node = match (ta, tb) {
                (Some(_), Some(_)) => nets.n(con.a.comp, &con.a.interface) as i32,
                _ => -1,
            };
            if let (Some(ta), Some(tb)) = (ta, tb) {
                ewires.push((ta, tb, layout.wires.len()));
            }
            layout.wires.push(WireGeo { pts, node, a: (ca, ga), b: (cb, gb) });
        }
        if !lo[0].is_finite() {
            lo = [-100.0, -100.0];
            hi = [100.0, 100.0];
        }
        layout.lo = [lo[0] - 24.0, lo[1] - 24.0];
        layout.hi = [hi[0] + 24.0, hi[1] + 24.0];

        // spanning forest over the electrical wires (root: a ground pin of every net if any)
        let np = pin_tab.len();
        let mut adj: Vec<Vec<(usize, usize, bool)>> = vec![vec![]; np];
        let mut uf: Vec<usize> = (0..np).collect();
        fn find(u: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while u[r] != r {
                r = u[r];
            }
            let mut j = i;
            while u[j] != r {
                let n = u[j];
                u[j] = r;
                j = n;
            }
            r
        }
        for (k, (a, b, _)) in ewires.iter().enumerate() {
            let (ra, rb) = (find(&mut uf, *a), find(&mut uf, *b));
            if ra != rb {
                uf[ra] = rb;
                adj[*a].push((*b, k, true));
                adj[*b].push((*a, k, false));
            }
        }
        let is_ground = |p: usize| comps[pin_tab[p].0].kind == "el_ground";
        let mut seen = vec![false; np];
        let mut order = vec![];
        let mut parent: Vec<Option<(usize, usize, bool)>> = vec![None; np];
        let mut roots: Vec<usize> = (0..np).filter(|p| is_ground(*p)).collect();
        roots.extend(0..np);
        for r in roots {
            if seen[r] {
                continue;
            }
            seen[r] = true;
            let mut stack = vec![r];
            while let Some(u) = stack.pop() {
                order.push(u);
                for &(v, k, fwd) in &adj[u] {
                    if !seen[v] {
                        seen[v] = true;
                        // wire k connects ewires[k].0 → ewires[k].1; `fwd` is true when u is its end a
                        parent[v] = Some((u, k, fwd));
                        stack.push(v);
                    }
                }
            }
        }
        let logic_meta = if has_logic {
            let cs = &project.study.circuit;
            Some(LogicVizMeta {
                vdd: cs.logic_vdd_default,
                vss: 0.0,
                vil_frac: cs.logic_vil_frac,
                vih_frac: cs.logic_vih_frac,
                buses,
                violations: Vec::new(),
            })
        } else {
            None
        };
        let viz = CircuitViz { layout, machines, logic_meta, ..Default::default() };
        Recorder { viz, comps, pin_tab, order, parent, ewires, motors }
    }

    /// Currents into every pin of every component (index of the pin table) from the node-based
    /// element contributions.
    fn pin_currents(&self, circ: &Circuit) -> Vec<f64> {
        let mut out = vec![0.0; self.pin_tab.len()];
        for c in &self.comps {
            let mut cs: Vec<(usize, f64)> = vec![];
            for &ei in &c.elems {
                cs.extend(contribs(&circ.elems[ei], &circ.x, circ.n_nodes, circ.t));
            }
            let mut used: Vec<usize> = vec![];
            for (_, node, pi) in &c.pins {
                if used.contains(node) {
                    continue;
                }
                used.push(*node);
                out[*pi] = cs.iter().filter(|x| x.0 == *node).map(|x| x.1).sum();
            }
        }
        out
    }

    /// Wire currents (a → b) from the pin currents (into the components) by KCL over the tree.
    fn wire_flows<
        T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Neg<Output = T>,
    >(
        &self,
        pin_i: &[T],
        n_wires: usize,
    ) -> Vec<T> {
        // current leaving a pin into the wires
        let mut sub: Vec<T> = pin_i.iter().map(|x| -*x).collect();
        let mut out = vec![T::default(); n_wires];
        for &u in self.order.iter().rev() {
            if let Some((p, k, fwd)) = self.parent[u] {
                let s = sub[u];
                // current from u toward the parent; fwd: parent is end a of the wire, u is end b
                let wi = self.ewires[k].2;
                out[wi] = if fwd { -s } else { s };
                sub[p] = sub[p] + s;
            }
        }
        out
    }

    fn comp_state(&self, circ: &Circuit, ci: usize, pin_i: &[f64], vol: &dyn Fn(usize) -> f64) -> CompSt {
        let c = &self.comps[ci];
        let mut st = CompSt::default();
        let (a, b) = c.main;
        let va = c.pins.get(a).map(|p| vol(p.1)).unwrap_or(0.0);
        let vb = c.pins.get(b).map(|p| vol(p.1)).unwrap_or(0.0);
        st.v = fin(va - vb);
        st.i = fin(c.pins.get(a).map(|p| pin_i[p.2]).unwrap_or(0.0));
        st.p = fin(c.pins.iter().map(|p| vol(p.1) * pin_i[p.2]).sum::<f64>());
        for &ei in &c.elems {
            let e = &circ.elems[ei];
            match &e.kind {
                Kind::Sw(s) => {
                    let ch = match s.spec.kind {
                        super::devices::SwitchKind::Igbt => s.tr_on,
                        super::devices::SwitchKind::Diode => false,
                        _ => s.gate_on,
                    };
                    let on = (ch as u8) | ((s.d_on as u8) << 1);
                    if c.kind.starts_with("el_half") || c.kind == "el_hbridge" || c.kind == "el_inverter3" {
                        // converter legs: (duty, high-side on, low-side on) per leg, in element order
                        if e.tag.ends_with("high-side") {
                            let li = if let Gate::Driven(k) = s.gate { k / 2 } else { 0 };
                            while st.x.len() < 3 * (li + 1) {
                                st.x.push(0.0);
                            }
                            st.x[3 * li] = fin(circ.legs.get(li).map(|l| l.duty).unwrap_or(0.0));
                            st.x[3 * li + 1] = if on != 0 { 1.0 } else { 0.0 };
                            st.on |= on;
                        } else if e.tag.ends_with("low-side") {
                            let li = if let Gate::Driven(k) = s.gate { k / 2 } else { 0 };
                            while st.x.len() < 3 * (li + 1) {
                                st.x.push(0.0);
                            }
                            st.x[3 * li + 2] = if on != 0 { 1.0 } else { 0.0 };
                            st.on |= on;
                        }
                    } else {
                        st.on = on;
                    }
                    if s.spec.thermal.r_jc > 0.0 || s.spec.thermal.r_ca > 0.0 || s.ext_case {
                        st.temp = Some(fin(s.tj));
                    }
                }
                Kind::Diode { id, .. } => st.on = if id.abs() > 1e-6 { 2 } else { 0 },
                Kind::AvgLeg { leg, duty, .. } => {
                    let _ = leg;
                    st.x.extend([fin(*duty), 0.0, 0.0]);
                }
                Kind::R { heat: Some(h), .. } => st.temp = Some(fin(h.t)),
                Kind::Ind(l) => {
                    if let Some(h) = &l.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Pmsm(m) => {
                    st.x = vec![fin(m.mech.omega), fin(m.mech.theta), fin(m.te)];
                    if let Some(h) = &m.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Im(m) => {
                    st.x = vec![fin(m.mech.omega), fin(m.mech.theta), fin(m.te)];
                    if let Some(h) = &m.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Dcm(m) => {
                    st.x = vec![fin(m.mech.omega), fin(m.mech.theta), fin(m.te)];
                    if let Some(h) = &m.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Batt(b) => {
                    st.x = vec![fin(b.soc), fin(b.ocv_pack())];
                    if let Some(h) = &b.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::P2dCell(c) => {
                    st.x = vec![fin(c.soc), fin(c.ocv)];
                    st.temp = Some(fin(c.temp_k - 273.15));
                }
                Kind::FuelCell(fc) => {
                    st.x = vec![fin(fc.v_cell), fin(fc.mdot_h2)];
                    st.temp = Some(fin(fc.solver.cfg.temp_k - 273.15));
                }
                Kind::Pv(c) => {
                    st.x = vec![fin(c.g)];
                    st.temp = Some(fin(c.temp()));
                }
                Kind::Tec(m) => {
                    st.x = vec![fin(m.q_c), fin(m.q_h)];
                    // Tec stores side temperatures in K; CompSt::temp is °C.
                    st.temp = Some(fin(0.5 * (m.t_h + m.t_c) - 273.15));
                }
                Kind::V(s) => {
                    st.v = fin(vol(s.p) - vol(s.n));
                }
                Kind::I(s) => {
                    st.v = fin(vol(s.p) - vol(s.n));
                    st.i = fin(-s.last);
                }
                Kind::Mosfet(m) => {
                    st.on = if m.eval.ids.abs() > 1e-6 { 1 } else { 0 };
                    st.x = vec![fin(m.eval.gm), fin(m.eval.gds)];
                    if m.heat.is_some() {
                        st.temp = Some(fin(m.tj));
                    }
                }
                Kind::Bjt(b) => {
                    st.on = if b.eval.ic.abs() > 1e-6 { 1 } else { 0 };
                    st.x = vec![fin(b.eval.gm)];
                    if b.heat.is_some() {
                        st.temp = Some(fin(b.tj));
                    }
                }
                Kind::Shockley(s) => {
                    st.on = if s.id_dc.abs() > 1e-6 { 2 } else { 0 };
                    if s.heat.is_some() {
                        st.temp = Some(fin(s.tj));
                    }
                }
                Kind::OpAmp(o) => {
                    st.x = vec![fin(o.v1_op)];
                    if let Some(h) = &o.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Comparator(c) => st.on = if c.high { 1 } else { 0 },
                Kind::Schmitt(s) => st.on = if s.target_high() { 1 } else { 0 },
                Kind::Gate(g) => {
                    st.on = if g.logic_out { 1 } else { 0 };
                    if let Some(h) = &g.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Dff(d) => {
                    st.on = if d.logic_q { 1 } else { 0 };
                    st.x = vec![d.violations as f32];
                    if let Some(h) = &d.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::DLatch(l) => {
                    st.on = if l.logic_q { 1 } else { 0 };
                    if let Some(h) = &l.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Clock(c) => st.on = if c.logic(circ.t) { 1 } else { 0 },
                Kind::Pattern(p) => st.x = vec![p.eval_bus(circ.t) as f32],
                Kind::Adc(a) => st.x = vec![a.code as f32, fin(a.sig_out)],
                Kind::Dac(d) => st.x = vec![d.code as f32, fin(d.v_target)],
                Kind::SatInd(s) => {
                    st.x = vec![fin(s.psi_op), fin(s.ld_op)];
                    if let Some(h) = &s.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                Kind::Solenoid(s) => {
                    st.x = vec![fin(s.mech.theta), fin(s.mech.omega), fin(s.eval.f_em)];
                    if let Some(h) = &s.heat {
                        st.temp = Some(fin(h.t));
                    }
                }
                _ => {}
            }
        }
        // controllers (no elements): their signals
        if let Some(k) = circ.ctrls.iter().find(|k| k.comp == c.name) {
            st.x = match &k.kind {
                CtrlKind::Foc(f) => vec![
                    fin(f.w_ref * 30.0 / std::f64::consts::PI),
                    fin(f.t_ref),
                    fin(f.idq_ref[0]),
                    fin(f.idq_ref[1]),
                    fin(f.idq[0]),
                    fin(f.idq[1]),
                    fin(f.vdq[0]),
                    fin(f.vdq[1]),
                ],
                CtrlKind::Vhz(f) => vec![fin(f.f), fin(f.vpk)],
                CtrlKind::Dc(f) => vec![fin(f.w_ref * 30.0 / std::f64::consts::PI), fin(f.i_ref), fin(f.u)],
                CtrlKind::Afe(f) => vec![fin(f.vdc_r), fin(f.idq_ref[0]), fin(f.idq_ref[1]), fin(f.p)],
                CtrlKind::Dab(f) => vec![fin(f.v_r), fin(f.v2), fin(f.d * 180.0), fin(f.i_cmd)],
            };
        }
        st
    }

    /// Records the state of the circuit at the present time.
    pub fn sample(&mut self, rt: &Runtime) {
        self.sample_at(rt, None);
    }

    /// Like [`Recorder::sample`] with the frame stamped `t` (static studies: 0 initial, 1 equilibrium).
    pub fn sample_at(&mut self, rt: &Runtime, t: Option<f64>) {
        let circ = &rt.circuit;
        let vol = |n: usize| if n == 0 { 0.0 } else { circ.x.get(n - 1).copied().unwrap_or(0.0) };
        let pin_i = self.pin_currents(circ);
        let flows = self.wire_flows(&pin_i, self.viz.layout.wires.len());
        let frame = CircFrame {
            t: t.unwrap_or(circ.t),
            v: (0..circ.n_nodes).map(|n| fin(vol(n))).collect(),
            w: flows.iter().map(|x| fin(*x)).collect(),
            c: (0..self.comps.len()).map(|ci| self.comp_state(circ, ci, &pin_i, &vol)).collect(),
        };
        self.viz.frames.push(frame);
        if let Some(lm) = &mut self.viz.logic_meta {
            let mut push_if_new = |comp: &str, kind: &str, t_v: f64, count: u64| {
                let last = lm.violations.iter().rev().find(|v| v.comp == comp && v.kind == kind);
                if last.is_none_or(|v| v.count != count || (v.t - t_v).abs() > 1e-18) {
                    lm.violations.push(LogicViolationMeta {
                        comp: comp.to_string(),
                        kind: kind.to_string(),
                        t: t_v,
                        count,
                    });
                }
            };
            for e in &circ.elems {
                if let Kind::Dff(d) = &e.kind
                    && d.violations > 0
                {
                    if d.setup_violations > 0 {
                        let t_s = d.last_setup_violation_t.or(d.last_violation_t).unwrap_or(circ.t);
                        push_if_new(&e.comp, "setup", t_s, d.setup_violations);
                    }
                    if d.hold_violations > 0 {
                        let t_h = d.last_hold_violation_t.or(d.last_violation_t).unwrap_or(circ.t);
                        push_if_new(&e.comp, "hold", t_h, d.hold_violations);
                    }
                }
            }
        }
        if !self.motors.is_empty() {
            let m = self.motors.iter().map(|mr| motor_state(circ, mr)).collect();
            self.viz.motor_frames.push(MotorFrame { m });
        }
    }

    /// AC steady state of the sweep: complex node voltages, wire and component currents at
    /// each frequency (about 200 frequencies at most).
    pub fn sample_ac(&mut self, rt: &Runtime, freqs: &[f64]) {
        let circ = &rt.circuit;
        let step = freqs.len().div_ceil(200).max(1);
        for f in freqs.iter().step_by(step) {
            let (xs, inject) = match circ.ac_solve(*f, None) {
                Ok(xs) if xs.iter().any(|x| x.norm_sqr() > 1e-60) || rt.zprobes.is_empty() => (xs, None),
                Ok(_) => {
                    let (_, p, n) = rt.zprobes[0];
                    let Ok(xz) = circ.ac_solve(*f, Some((p, n))) else { continue };
                    (xz, Some((p, n)))
                }
                Err(_) => continue,
            };
            let vol =
                |n: usize| if n == 0 { Complex64::new(0.0, 0.0) } else { xs.get(n - 1).copied().unwrap_or_default() };
            let mut pin_i = vec![Complex64::new(0.0, 0.0); self.pin_tab.len()];
            for c in &self.comps {
                let mut cs: Vec<(usize, Complex64)> = vec![];
                for &ei in &c.elems {
                    cs.extend(ac_contribs(circ, &circ.elems[ei], &xs, *f, inject));
                }
                let mut used: Vec<usize> = vec![];
                for (_, node, pi) in &c.pins {
                    if used.contains(node) {
                        continue;
                    }
                    used.push(*node);
                    pin_i[*pi] = cs.iter().filter(|x| x.0 == *node).map(|x| x.1).sum();
                }
            }
            let flows = self.wire_flows(&pin_i, self.viz.layout.wires.len());
            let pair = |z: Complex64| [fin(z.re), fin(z.im)];
            let comps: Vec<[[f32; 2]; 2]> = self
                .comps
                .iter()
                .map(|c| {
                    let (a, b) = c.main;
                    let va = c.pins.get(a).map(|p| vol(p.1)).unwrap_or_default();
                    let vb = c.pins.get(b).map(|p| vol(p.1)).unwrap_or_default();
                    let i = c.pins.get(a).map(|p| pin_i[p.2]).unwrap_or_default();
                    [pair(va - vb), pair(i)]
                })
                .collect();
            self.viz.ac.push(AcFrame {
                f: *f,
                v: (0..circ.n_nodes).map(|n| pair(vol(n))).collect(),
                w: flows.iter().map(|z| pair(*z)).collect(),
                c: comps,
            });
        }
    }

    pub fn finish(self) -> CircuitViz {
        self.viz
    }
}

fn label_of(c: &crate::model::Component, p: &P) -> String {
    let num = |k: &str| p.num(k).unwrap_or(0.0);
    match c.kind.as_str() {
        "el_resistor" => si(num("r"), "Ω"),
        "el_capacitor" => si(num("c"), "F"),
        "el_inductor" => si(num("l"), "H"),
        "el_vsource" | "el_isource" => {
            let u = if c.kind == "el_vsource" { "V" } else { "A" };
            match p.choice("wave").as_str() {
                "Sine" => format!("{} {} sine", si(num("amp"), u), si(num("freq"), "Hz")),
                "Pulse" => format!("{} pulse", si(num("v2"), u)),
                "Function" => "f(t)".into(),
                _ => si(num("dc"), u),
            }
        }
        "el_pwm" => format!("{} PWM", si(num("fsw"), "Hz")),
        "el_transformer" => format!("n = {}", fmt_num(num("ratio"))),
        "el_ideal_transformer" => format!("n = {}", fmt_num(num("ratio"))),
        "el_coupled_inductors" => format!("k = {}", fmt_num(num("k"))),
        "el_vcvs" => format!("µ = {}", fmt_num(num("mu"))),
        "el_vccs" => format!("gm = {}", si(num("gm"), "S")),
        "el_mosfet" | "el_igbt" | "el_diode" | "el_switch" => {
            if c.kind == "el_switch" {
                format!("Ron {}", si(num("r_on"), "Ω"))
            } else {
                match c.params.get("preset") {
                    Some(Value::Choice(s)) if s != "Custom" => {
                        s.split(" (").next().unwrap_or("").chars().take(24).collect()
                    }
                    _ => String::new(),
                }
            }
        }
        "el_half_bridge" | "el_hbridge" | "el_inverter3" => si(num("fsw"), "Hz"),
        "el_nmos" | "el_pmos" => format!("W/L {}/{}", si(num("w"), "m"), si(num("l"), "m")),
        "el_npn" | "el_pnp" => match c.params.get("preset") {
            Some(Value::Choice(s)) if s != "Custom" => s.chars().take(24).collect(),
            _ => format!("β={}", fmt_num(num("bf"))),
        },
        "el_opamp" => format!("GBW {}", si(num("gbw"), "Hz")),
        "el_comparator" => format!("tpd {}", si(num("tpd"), "s")),
        "el_schmitt" => {
            if p.boolean("inverting") {
                "INV Schmitt".into()
            } else {
                "Schmitt".into()
            }
        }
        "el_gate" => p.choice("func"),
        "el_dff" => "DFF".into(),
        "el_dlatch" => "DLatch".into(),
        "el_clock" => si(num("freq"), "Hz"),
        "el_pattern" => format!("{}b {}", p.int("width").unwrap_or(4), si(num("f_bit"), "Hz")),
        "el_adc" => format!("{}-bit ADC", p.int("bits").unwrap_or(8)),
        "el_dac" => format!("{}-bit DAC", p.int("bits").unwrap_or(8)),
        "el_saturable_inductor" => p.choice("model"),
        "el_solenoid" => format!("N={}", fmt_num(num("n_turns"))),
        "el_battery" => {
            let ns = num("ns").round().max(1.0);
            let np = num("np").round().max(1.0);
            if ns > 1.0 || np > 1.0 {
                format!("{}s{}p {} Ah", fmt_num(ns), fmt_num(np), fmt_num(num("capacity") * np))
            } else {
                format!("{} Ah", fmt_num(num("capacity")))
            }
        }
        "el_pv" => format!("{} / {}", si(num("voc"), "V"), si(num("isc"), "A")),
        "el_peltier" => {
            if p.choice("spec") == super::defs::TEC_SPECS[1] {
                format!("{} / {}", si(num("i_max"), "A"), si(num("v_max"), "V"))
            } else {
                format!("α {}", si(num("alpha"), "V/K"))
            }
        }
        "el_thermostat" => format!("{}–{} K", fmt_num(num("T_lo")), fmt_num(num("T_hi"))),
        "el_voice_coil" => format!("Bl {}, {}", fmt_num(num("bl")), si(num("re"), "Ω")),
        "mag_winding" => format!(
            "N={}",
            fmt_num(p.int("turns").map(|n| n as f64).or_else(|_| p.num("turns")).unwrap_or(0.0))
        ),
        "mag_mmf" => format!("N={}", fmt_num(num("turns"))),
        "echem_p2d_cell" => "P2D Cell".into(),
        "echem_fuel_cell" => p.choice("tech"),
        "voltage_bc" => "Electrode".into(),
        _ => String::new(),
    }
}

// ----------------------------------------------------------------------------------- machines

fn machine_geo(
    project: &Project,
    rt: &Runtime,
    c: &crate::model::Component,
    e: usize,
    ctrl: Option<usize>,
) -> MotorGeo {
    let circ = &rt.circuit;
    let _ = project;
    let mut g = MotorGeo { comp: c.name.clone(), ..Default::default() };
    g.coupled = rt.links.iter().any(|l| l.elem == e);
    match &circ.elems[e].kind {
        Kind::Pmsm(m) => {
            g.kind = "pmsm".into();
            g.pp = m.pp;
            g.rs = m.rs0;
            g.ld = m.ld;
            g.lq = m.lq;
            g.psif = m.psif;
            g.j = m.mech.j;
        }
        Kind::Im(m) => {
            g.kind = "im".into();
            g.pp = m.pp;
            g.rs = m.rs0;
            g.rr = m.rr0;
            g.lsgm = m.lsgm;
            g.lm = m.lm;
            g.j = m.mech.j;
        }
        Kind::Dcm(m) => {
            g.kind = "dcm".into();
            g.pp = 1.0;
            g.rs = m.ra0;
            g.la = m.la;
            g.psif = m.k;
            g.j = m.mech.j;
        }
        _ => {}
    }
    if let Some(k) = ctrl.map(|i| &circ.ctrls[i]) {
        g.ctrl_comp = k.comp.clone();
        g.n_legs = k.legs.len();
        match &k.kind {
            CtrlKind::Foc(f) => {
                g.ctrl = "FOC".into();
                g.i_max = f.i_max;
                g.vdc = f.vdc_nom;
                // field weakening holds the steady-state voltage at (1 − headroom) of the limit: its envelope is the drive's
                let vmax = f.k_u * f.vdc_nom * f.v_lim * if f.fw { 1.0 - super::control::FW_HEADROOM } else { 1.0 };
                g.limit = pmsm_limit(&g, f.i_max, vmax);
                g.limit_label = format!(
                    "torque limit: |i| ≤ {} A, |v| ≤ {} V{}",
                    fmt_num(f.i_max),
                    fmt_num((vmax * 10.0).round() / 10.0),
                    if f.fw { " (field weakening)" } else { "" }
                );
            }
            CtrlKind::Vhz(f) => {
                g.ctrl = "V/Hz".into();
                g.vdc = f.vdc_nom;
            }
            CtrlKind::Dc(f) => {
                g.ctrl = "DC drive".into();
                g.i_max = f.i_max;
                g.vdc = f.vdc_nom;
                let w_nl = f.vdc_nom / g.psif.max(1e-12);
                let t_stall = g.psif * (f.vdc_nom / g.rs.max(1e-9));
                let t_cap = g.psif * f.i_max;
                // voltage line cut by the current limit
                let w_k = (f.vdc_nom - g.rs * f.i_max) / g.psif.max(1e-12);
                g.limit = vec![
                    [0.0, t_cap.min(t_stall) as f32],
                    [w_k.max(0.0) as f32, t_cap.min(t_stall) as f32],
                    [w_nl as f32, 0.0],
                ];
                g.limit_label = format!("limit: |i| ≤ {} A, supply {} V", fmt_num(f.i_max), fmt_num(f.vdc_nom));
            }
            CtrlKind::Afe(_) | CtrlKind::Dab(_) => {}
        }
    }
    g
}

/// Maximum-torque envelope of a PMSM over the speed (current and voltage limits).
fn pmsm_limit(g: &MotorGeo, i_max: f64, vmax: f64) -> Vec<[f32; 2]> {
    let (pp, rs, ld, lq, psif) = (g.pp, g.rs, g.ld, g.lq, g.psif);
    let we_max = 6.0 * vmax / psif.max(1e-9);
    let mut out = vec![];
    let n = 60;
    for k in 0..=n {
        let wm = (k as f64 / n as f64) * 3.0 * we_max / pp.max(1.0);
        let we = pp * wm;
        let mut best = 0.0f64;
        let m = 40;
        for a in 0..=m {
            for b in 0..=m {
                let id = -i_max + 2.0 * i_max * a as f64 / m as f64;
                let iq = i_max * b as f64 / m as f64;
                if id * id + iq * iq > i_max * i_max {
                    continue;
                }
                let vd = rs * id - we * lq * iq;
                let vq = rs * iq + we * (ld * id + psif);
                if vd * vd + vq * vq > vmax * vmax {
                    continue;
                }
                let t = 1.5 * pp * (psif * iq + (ld - lq) * id * iq);
                best = best.max(t);
            }
        }
        out.push([wm as f32, best as f32]);
        if best <= 0.0 && k > 2 {
            break;
        }
    }
    out
}

fn motor_state(circ: &Circuit, mr: &MotorRec) -> MState {
    let mut s = MState::default();
    let e = &circ.elems[mr.elem];
    let t = circ.t;
    match &e.kind {
        Kind::Pmsm(m) => {
            s.th = fin(m.mech.theta);
            s.w = fin(m.mech.omega);
            s.th_e = fin(m.th_e);
            s.te = fin(m.te);
            s.tl = fin(m.mech.load_torque(t));
            s.iabc = m.iabc.map(fin);
            s.vabc = m.vabc.map(fin);
            s.idq = m.idq.map(fin);
            s.vdq = m.vdq.map(fin);
            let (sn, cs) = m.th_e.sin_cos();
            s.iab = [fin(cs * m.idq[0] - sn * m.idq[1]), fin(sn * m.idq[0] + cs * m.idq[1])];
            s.psi = m.psi.map(fin);
            s.p_el = fin(m.p_el);
            s.p_mech = fin(m.te * m.mech.omega);
            s.p_cu = fin(m.p_cu);
            s.temp = m.heat.as_ref().map(|h| fin(h.t));
        }
        Kind::Im(m) => {
            s.th = fin(m.mech.theta);
            s.w = fin(m.mech.omega);
            s.th_e = fin(m.th_e);
            s.te = fin(m.te);
            s.tl = fin(m.mech.load_torque(t));
            s.iabc = m.iabc.map(fin);
            s.vabc = m.vabc.map(fin);
            s.iab = m.iab.map(fin);
            s.vdq = m.vab.map(fin);
            s.psi = [fin(m.x[0]), fin(m.x[1])];
            s.psir = [fin(m.x[2]), fin(m.x[3])];
            s.p_el = fin(m.p_el);
            s.p_mech = fin(m.te * m.mech.omega);
            s.p_cu = fin(m.p_cu);
            s.temp = m.heat.as_ref().map(|h| fin(h.t));
        }
        Kind::Dcm(m) => {
            s.th = fin(m.mech.theta);
            s.w = fin(m.mech.omega);
            s.te = fin(m.te);
            s.tl = fin(m.mech.load_torque(t));
            s.idq = [fin(m.i), 0.0];
            s.vdq = [fin(m.v), fin(m.k * m.mech.omega)];
            s.p_el = fin(m.p_el);
            s.p_mech = fin(m.te * m.mech.omega);
            s.p_cu = fin(m.p_cu);
            s.temp = m.heat.as_ref().map(|h| fin(h.t));
        }
        _ => {}
    }
    if let Some(k) = mr.ctrl.map(|i| &circ.ctrls[i]) {
        for (j, l) in k.legs.iter().take(3).enumerate() {
            s.duty[j] = fin(circ.legs.get(*l).map(|l| l.duty).unwrap_or(0.0));
        }
        s.vdc = fin(vol_of(circ, k.dc.0) - vol_of(circ, k.dc.1));
        let lim = k.kind.limits();
        s.m_idx = fin(lim.m_idx);
        s.v_ratio = fin(lim.v_ratio);
        s.i_lim = if lim.i_lim { 1.0 } else { 0.0 };
        match &k.kind {
            CtrlKind::Foc(f) => {
                s.idq_ref = f.idq_ref.map(fin);
                s.w_ref = fin(f.w_ref);
                s.t_ref = fin(f.t_ref);
                s.vdq = f.vdq.map(fin);
            }
            CtrlKind::Vhz(f) => s.f_s = fin(f.f),
            CtrlKind::Dc(f) => {
                s.idq_ref = [fin(f.i_ref), 0.0];
                s.w_ref = fin(f.w_ref);
            }
            CtrlKind::Afe(_) | CtrlKind::Dab(_) => {}
        }
    }
    s
}

fn vol_of(c: &Circuit, n: usize) -> f64 {
    if n == 0 { 0.0 } else { c.x.get(n - 1).copied().unwrap_or(0.0) }
}

/// Deterministic human-readable net names for every non-ground circuit node `1..layout.n_nodes`,
/// returning `(node_index, net_name)` pairs derived from the schematic pins attached to each net.
pub fn named_nets(layout: &CircuitLayout) -> Vec<(usize, String)> {
    let n = layout.n_nodes;
    if n <= 1 {
        return Vec::new();
    }
    let mut pins_of: Vec<Vec<(String, String)>> = vec![Vec::new(); n];
    for comp in &layout.comps {
        for pin in &comp.pins {
            if pin.node > 0 && (pin.node as usize) < n {
                pins_of[pin.node as usize].push((comp.name.clone(), pin.name.clone()));
            }
        }
    }
    let mut out = Vec::with_capacity(n - 1);
    for (nd, list) in pins_of.iter_mut().enumerate().skip(1) {
        list.sort();
        list.dedup();
        let name = if let Some((comp, pin)) = list.first() {
            format!("N{nd} ({comp}.{pin})")
        } else {
            format!("N{nd}")
        };
        out.push((nd, name));
    }
    out
}

/// Returns all named non-ground circuit net voltage time series `(net_name, voltages_v)`
/// from a recorded [`CircuitViz`] (aligned with `viz.frames[k].t`).
pub fn named_net_voltage_series(viz: &CircuitViz) -> Vec<(String, Vec<f64>)> {
    let nets = named_nets(&viz.layout);
    let nf = viz.frames.len();
    nets.into_iter()
        .map(|(nd, name)| {
            let mut vals = Vec::with_capacity(nf);
            for fr in &viz.frames {
                vals.push(fr.v.get(nd).copied().unwrap_or(0.0) as f64);
            }
            (name, vals)
        })
        .collect()
}

/// Formats all named non-ground circuit net voltage histories as a standalone CSV table
/// (`time [s],Net <name> | voltage [V],...`).
pub fn net_voltages_csv(viz: &CircuitViz) -> String {
    let series = named_net_voltage_series(viz);
    if series.is_empty() || viz.frames.is_empty() {
        return String::new();
    }
    let mut s = String::from("time [s]");
    for (name, _) in &series {
        s.push_str(&format!(",Net {name} | voltage [V]"));
    }
    s.push('\n');
    for (k, fr) in viz.frames.iter().enumerate() {
        s.push_str(&format!("{:.9e}", fr.t));
        for (_, vals) in &series {
            let v = vals.get(k).copied().unwrap_or(0.0);
            s.push_str(&format!(",{v:.9e}"));
        }
        s.push('\n');
    }
    s
}

/// Steady-state torque of an induction machine over the mechanical speed at stator angular
/// frequency `ws` (rad/s) and voltage amplitude `v` (peak phase): (speed [rad/s], torque).
pub fn im_characteristic(g: &MotorGeo, ws: f64, v: f64, wm_max: f64) -> Vec<[f32; 2]> {
    let n = 120;
    (0..=n)
        .map(|k| {
            let wm = -0.2 * wm_max + 1.4 * wm_max * k as f64 / n as f64;
            let we = g.pp * wm;
            let wsl = ws - we;
            let b = g.rr / g.lsgm;
            let c = g.rr / g.lm;
            // rotor flux = kk * stator flux
            let kk = Complex64::new(b, 0.0) / Complex64::new(b + c, wsl);
            let a = Complex64::new(g.rs / g.lsgm, ws) - Complex64::new(g.rs / g.lsgm, 0.0) * kk;
            let psi_s = Complex64::new(v, 0.0) / a;
            let psi_r = kk * psi_s;
            let t = 1.5 * g.pp / g.lsgm * (psi_s * psi_r.conj()).im;
            [fin(wm), fin(t)]
        })
        .collect()
}

/// Synthesizes [`MotorGeo`] and [`MotorFrame`] entries from completed 2D/3D FE magnetics results
/// (`mag_domain_2d` / `mag_domain_3d` wired to `mag_winding` and a rotating `mag_motion_link`),
/// so FE rotating machine models populate the Motor results tab (`RTab::Motor`) even without a
/// lumped `el_pmsm` / `el_induction` / `el_dc_motor` circuit element.
///
/// Uses amplitude-invariant Clarke (`α, β`) and Park (`d, q`) transforms on up to 3 phase
/// windings:
/// $$i_\alpha = \tfrac{1}{3}(2 i_a - i_b - i_c), \quad i_\beta = \tfrac{1}{\sqrt{3}}(i_b - i_c)$$
/// $$i_d = \cos\theta_e\,i_\alpha + \sin\theta_e\,i_\beta, \quad i_q = -\sin\theta_e\,i_\alpha + \cos\theta_e\,i_\beta$$
/// Electrical power is $P_{\text{el}} = \sum_k v_k i_k$ [W], mechanical power is
/// $P_{\text{mech}} = T_e \omega$ [W], and copper loss uses recorded `"copper loss"` channels.
/// Spill-safe: reads via `res.sample_count()`, `res.time_at()`, and `res.channel_at()`.
pub fn augment_fe_motors(project: &Project, res: &mut crate::run::CaseResult) {
    let nt = res.sample_count();
    if nt == 0 {
        return;
    }
    let find_ch = |comp: &str, name: &str| res.channels.iter().position(|m| m.comp == comp && m.name == name);
    let val_at = |ci: Option<usize>, k: usize| ci.and_then(|i| res.channel_at(i, k)).unwrap_or(0.0);

    // Collect magnetic domain adjacency via project connections.
    let mag_children = |dom_id: u32, want_kind: &str| -> Vec<&crate::model::Component> {
        let mut out = Vec::new();
        for con in &project.connections {
            let other = if con.a.comp == dom_id {
                Some(con.b.comp)
            } else if con.b.comp == dom_id {
                Some(con.a.comp)
            } else {
                None
            };
            if let Some(oid) = other
                && let Some(c) = project.comp(oid)
                && c.kind == want_kind
                && !out.iter().any(|x: &&crate::model::Component| x.id == c.id)
            {
                out.push(c);
            }
        }
        out
    };

    let mut fe_motors: Vec<(MotorGeo, Vec<MState>)> = Vec::new();
    for dom in project.components.iter().filter(|c| matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_3d")) {
        if res.circ.as_ref().is_some_and(|cv| cv.machines.iter().any(|m| m.comp == dom.name)) {
            continue;
        }
        let motions = mag_children(dom.id, "mag_motion_link");
        let Some(mot) = motions.into_iter().find(|m| {
            find_ch(&m.name, "displacement").is_some_and(|ci| res.channels[ci].unit == "rad")
                || find_ch(&m.name, "velocity").is_some_and(|ci| res.channels[ci].unit == "rad/s")
        }) else {
            continue;
        };
        let mut windings = mag_children(dom.id, "mag_winding");
        if windings.is_empty() {
            continue;
        }
        windings.sort_by(|a, b| a.name.cmp(&b.name));

        let mp = P { comp: mot, project, case: res.case };
        let axis_raw = mp.vec3("axis").unwrap_or([0.0, 0.0, 1.0]);
        let an = (axis_raw[0] * axis_raw[0] + axis_raw[1] * axis_raw[1] + axis_raw[2] * axis_raw[2]).sqrt();
        let axis = if an > 1e-12 { [axis_raw[0] / an, axis_raw[1] / an, axis_raw[2] / an] } else { [0.0, 0.0, 1.0] };

        let ch_th = find_ch(&mot.name, "displacement");
        let ch_w = find_ch(&mot.name, "velocity");
        let ch_tx = find_ch(&mot.name, "torque x");
        let ch_ty = find_ch(&mot.name, "torque y");
        let ch_tz = find_ch(&mot.name, "torque z");
        if ch_tx.is_none() && ch_ty.is_none() && ch_tz.is_none() {
            continue;
        }

        let nw = windings.len();
        let ch_i: Vec<Option<usize>> = windings.iter().map(|w| find_ch(&w.name, "current")).collect();
        let ch_v: Vec<Option<usize>> = windings.iter().map(|w| find_ch(&w.name, "voltage")).collect();
        let ch_psi: Vec<Option<usize>> = windings.iter().map(|w| find_ch(&w.name, "flux linkage Ψ")).collect();
        let ch_pcu: Vec<Option<usize>> = windings.iter().map(|w| find_ch(&w.name, "copper loss")).collect();
        let rs_avg = windings
            .iter()
            .map(|w| {
                let wp = P { comp: w, project, case: res.case };
                wp.num("r_dc").unwrap_or(0.0) + wp.num("r_end").unwrap_or(0.0)
            })
            .sum::<f64>()
            / nw as f64;
        let geo = MotorGeo {
            comp: dom.name.clone(),
            kind: "fe_motor".into(),
            pp: 1.0,
            rs: rs_avg,
            coupled: true,
            ..Default::default()
        };

        let inv_sqrt3 = 1.0 / 3.0f64.sqrt();
        let mut states = Vec::with_capacity(nt);
        for k in 0..nt {
            let th = val_at(ch_th, k);
            let w = val_at(ch_w, k);
            let te = axis[0] * val_at(ch_tx, k) + axis[1] * val_at(ch_ty, k) + axis[2] * val_at(ch_tz, k);
            let mut iabc = [0.0f64; 3];
            let mut vabc = [0.0f64; 3];
            let mut p_el = 0.0f64;
            let mut p_cu = 0.0f64;
            for j in 0..nw {
                let ij = val_at(ch_i[j], k);
                let vj = val_at(ch_v[j], k);
                if j < 3 {
                    iabc[j] = ij;
                    vabc[j] = vj;
                }
                p_el += vj * ij;
                p_cu += val_at(ch_pcu[j], k);
            }
            let (ia, ib) = match nw {
                1 => (iabc[0], 0.0),
                2 => (iabc[0], iabc[1]),
                _ => ((2.0 * iabc[0] - iabc[1] - iabc[2]) / 3.0, (iabc[1] - iabc[2]) * inv_sqrt3),
            };
            let (va, vb) = match nw {
                1 => (vabc[0], 0.0),
                2 => (vabc[0], vabc[1]),
                _ => ((2.0 * vabc[0] - vabc[1] - vabc[2]) / 3.0, (vabc[1] - vabc[2]) * inv_sqrt3),
            };
            let th_e = geo.pp * th;
            let (sn, cs) = th_e.sin_cos();
            let idq = [cs * ia + sn * ib, -sn * ia + cs * ib];
            let vdq = [cs * va + sn * vb, -sn * va + cs * vb];
            let psi0 = if nw >= 3 {
                (2.0 * val_at(ch_psi[0], k) - val_at(ch_psi[1], k) - val_at(ch_psi[2], k)) / 3.0
            } else {
                val_at(ch_psi[0], k)
            };
            let psi1 = if nw >= 3 {
                (val_at(ch_psi[1], k) - val_at(ch_psi[2], k)) * inv_sqrt3
            } else if nw == 2 {
                val_at(ch_psi[1], k)
            } else {
                0.0
            };
            states.push(MState {
                th: fin(th),
                w: fin(w),
                th_e: fin(th_e),
                te: fin(te),
                iabc: iabc.map(fin),
                vabc: vabc.map(fin),
                idq: idq.map(fin),
                vdq: vdq.map(fin),
                iab: [fin(ia), fin(ib)],
                psi: [fin(psi0), fin(psi1)],
                p_el: fin(p_el),
                p_mech: fin(te * w),
                p_cu: fin(p_cu),
                ..Default::default()
            });
        }
        fe_motors.push((geo, states));
    }

    if fe_motors.is_empty() {
        return;
    }
    let times: Vec<f64> = (0..nt).map(|k| res.time_at(k).unwrap_or(0.0)).collect();
    let cv = res.circ.get_or_insert_with(CircuitViz::default);
    if cv.frames.is_empty() {
        cv.frames = times
            .into_iter()
            .map(|t| CircFrame { t, ..Default::default() })
            .collect();
    }
    let nf = cv.frames.len().min(nt);
    let existing_m = cv.machines.len();
    if cv.motor_frames.len() < nf {
        cv.motor_frames.resize_with(nf, || MotorFrame { m: vec![MState::default(); existing_m] });
    }
    for f in cv.motor_frames.iter_mut().take(nf) {
        if f.m.len() < existing_m {
            f.m.resize(existing_m, MState::default());
        }
    }
    for (geo, states) in fe_motors {
        cv.machines.push(geo);
        for (k, st) in states.into_iter().take(nf).enumerate() {
            cv.motor_frames[k].m.push(st);
        }
    }
}

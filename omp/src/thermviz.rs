//! Visualization data of the heat transfer network and its coolant loops on the model map
//! (Thermal view): every thermal component, and every circuit component whose heat interface is wired,
//! with its heat interfaces, the heat-interface connections between them, the recorded channels that drive
//! its glyph, the temperature of every thermal node (a group of wired heat interfaces) at every frame
//! and the order of the coolant ring (Coolant Flow components chained from outlet to inlet).

use crate::circuit::viz::route;
use crate::library::{self, Domain};
use crate::model::{FnSpec, Project};
use crate::run::CaseResult;
use crate::thermal_net::{is_thermal, HeatNets, K0};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ThermViz {
    pub layout: ThermLayout,
    /// per frame and thermal node: temperature [K]
    pub temp: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ThermLayout {
    pub comps: Vec<ThermGeo>,
    pub links: Vec<ThermLink>,
    /// name of every thermal node (its thermal mass, else its first component)
    pub nets: Vec<String>,
    /// coolant ring: the Coolant Flow components (indices into `comps`) in flow order, starting at the pump
    pub ring: Vec<usize>,
    pub lo: [f32; 2],
    pub hi: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermGeo {
    pub name: String,
    pub kind: String,
    /// glyph class: mass, pump, pipe, conduction, convection, radiation, fixed, source, device
    pub role: String,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub pins: Vec<ThermPin>,
    /// recorded channels of the component: (name, index into the case's channels)
    pub ch: Vec<(String, usize)>,
    /// numeric attributes that matter for the glyph (pump losses, ...)
    pub par: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermPin {
    pub name: String,
    pub pos: [f32; 2],
    pub dir: [f32; 2],
    /// thermal node the pin belongs to (None: open pin, the component's own fluid / environment temperature)
    pub net: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermLink {
    pub a: (usize, usize),
    pub b: (usize, usize),
    pub pts: Vec<[f32; 2]>,
    pub net: Option<usize>,
    /// the line leaves / enters a Coolant Flow: (component, true when it is the outlet pin)
    pub stream: Option<(usize, bool)>,
}

fn role_of(kind: &str, p_heat: f64) -> &'static str {
    match kind {
        "th_mass" => "mass",
        "th_flow" if p_heat > 0.0 => "pump",
        "th_flow" => "pipe",
        "th_conduction" => "conduction",
        "th_convection" => "convection",
        "th_radiation" => "radiation",
        "th_temperature" => "fixed",
        "th_heat_source" | "th_reaction" => "source",
        _ => "device",
    }
}

/// Where the temperature of a thermal node is read from.
enum Src {
    /// channel index and offset to kelvin
    Ch(usize, f64),
    Fun(FnSpec),
}

/// Builds the thermal view of a finished case (every frame; static: initial and steady state; modal /
/// frequency: the base state). None for models without a heat network.
pub fn build(project: &Project, res: &CaseResult) -> Option<ThermViz> {
    if res.time.is_empty() || !project.components.iter().any(|c| is_thermal(&c.kind)) {
        return None;
    }
    let nets = HeatNets::new(project);
    let nn = nets.members.len();
    let mut layout = ThermLayout::default();
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut interface_geo: HashMap<(u32, String), (usize, usize, [f32; 2], [f32; 2])> = HashMap::new();
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    let chan = |comp: &str, name: &str| res.channels.iter().position(|m| m.comp == comp && m.name == name);
    let mut src: Vec<Option<Src>> = (0..nn).map(|_| None).collect();
    for c in &project.components {
        let heat: Vec<_> = library::interface_points(c).into_iter().filter(|(p, _, _)| p.domain == Domain::Heat).collect();
        if heat.is_empty() {
            continue;
        }
        let thermal = is_thermal(&c.kind);
        if !thermal && !heat.iter().any(|(p, _, _)| nets.wired(c.id, &p.name)) {
            continue;
        }
        let p = crate::assemble::P { comp: c, project, case: res.case };
        let p_heat = if c.kind == "th_flow" { p.num("p_heat").unwrap_or(0.0) } else { 0.0 };
        let ci = layout.comps.len();
        let size = library::map_size(c);
        let mut pins = vec![];
        for (pd, pos, dir) in heat {
            let net = nets.wired(c.id, &pd.name).then(|| nets.net(c.id, &pd.name)).flatten();
            // temperature source of the node this pin sits on
            if let Some(n) = net
                && src[n].is_none() {
                    let offset_of = |i: usize| if res.channels[i].unit.contains('C') { K0 } else { 0.0 };
                    let ch = match (c.kind.as_str(), pd.name.as_str()) {
                        ("th_mass", _) => chan(&c.name, "temperature"),
                        ("th_conduction", "a") => chan(&c.name, "temperature a"),
                        ("th_conduction", "b") => chan(&c.name, "temperature b"),
                        ("th_convection", "surface") | ("th_radiation", "surface") => chan(&c.name, "surface temperature"),
                        ("th_convection", "fluid") => chan(&c.name, "fluid temperature"),
                        ("th_radiation", "env") => chan(&c.name, "environment temperature"),
                        ("th_flow", "in") => chan(&c.name, "temperature in"),
                        ("th_flow", "out") => chan(&c.name, "temperature out"),
                        ("th_heat_source", _) | ("th_reaction", _) => chan(&c.name, "temperature"),
                        ("th_temperature", _) => None,
                        // refrigerant heat exchangers see the node as their secondary inlet / wall temperature
                        ("ref_condenser" | "ref_evaporator", _) => chan(&c.name, "secondary inlet temperature"),
                        ("ref_compressor", _) => None,
                        _ => chan(&c.name, "temperature"),
                    };
                    src[n] = match (ch, c.kind.as_str()) {
                        (Some(i), _) => Some(Src::Ch(i, offset_of(i))),
                        (None, "th_temperature") => Some(Src::Fun(p.func("T"))),
                        _ => None,
                    };
                }
            interface_geo.insert((c.id, pd.name.clone()), (ci, pins.len(), pos, dir));
            pins.push(ThermPin { name: pd.name.clone(), pos, dir, net });
        }
        lo[0] = lo[0].min(c.pos[0] - 0.5 * size[0]);
        lo[1] = lo[1].min(c.pos[1] - 0.5 * size[1]);
        hi[0] = hi[0].max(c.pos[0] + 0.5 * size[0]);
        hi[1] = hi[1].max(c.pos[1] + 0.5 * size[1]);
        let ch = res.channels.iter().enumerate().filter(|(_, m)| m.comp == c.name).map(|(i, m)| (m.name.clone(), i)).collect();
        index.insert(c.id, ci);
        let par = if c.kind == "th_flow" { vec![("p_heat".to_string(), p_heat)] } else { vec![] };
        layout.comps.push(ThermGeo { name: c.name.clone(), kind: c.kind.clone(), role: role_of(&c.kind, p_heat).into(), pos: c.pos, size, pins, ch, par });
    }
    if layout.comps.is_empty() {
        return None;
    }
    for con in &project.connections {
        let ka = (con.a.comp, con.a.interface.clone());
        let kb = (con.b.comp, con.b.interface.clone());
        let (Some(&(ca, ia, pa, da)), Some(&(cb, ib, pb, db))) = (interface_geo.get(&ka), interface_geo.get(&kb)) else { continue };
        let pts = if con.pts.is_empty() {
            route(pa, da, pb, db)
        } else {
            let mut v = vec![pa];
            v.extend(con.pts.iter().copied());
            v.push(pb);
            v
        };
        for q in &pts {
            lo[0] = lo[0].min(q[0]);
            lo[1] = lo[1].min(q[1]);
            hi[0] = hi[0].max(q[0]);
            hi[1] = hi[1].max(q[1]);
        }
        let stream = [(ca, ia), (cb, ib)].into_iter().find(|(c, _)| layout.comps[*c].kind == "th_flow").map(|(c, p)| (c, layout.comps[c].pins[p].name == "out"));
        let net = layout.comps[ca].pins[ia].net;
        layout.links.push(ThermLink { a: (ca, ia), b: (cb, ib), pts, net, stream });
    }
    layout.lo = [lo[0] - 30.0, lo[1] - 30.0];
    layout.hi = [hi[0] + 30.0, hi[1] + 30.0];

    // names of the thermal nodes: their thermal mass, else the first component on them
    layout.nets = nets
        .members
        .iter()
        .map(|m| {
            let name = |id: u32| project.comp(id).map(|c| c.name.clone()).unwrap_or_default();
            m.iter().find(|(id, _)| project.comp(*id).is_some_and(|c| c.kind == "th_mass")).or(m.first()).map(|(id, _)| name(*id)).unwrap_or_default()
        })
        .collect();

    // coolant ring: chain the streams from outlet to inlet, starting at the pump
    let flows: Vec<usize> = (0..layout.comps.len()).filter(|c| layout.comps[*c].kind == "th_flow").collect();
    let pin_net = |c: usize, n: &str| layout.comps[c].pins.iter().find(|p| p.name == n).and_then(|p| p.net);
    if let Some(&start) = flows.iter().find(|c| layout.comps[**c].role == "pump").or(flows.first()) {
        let mut ring = vec![start];
        let mut cur = start;
        while let Some(out) = pin_net(cur, "out") {
            let Some(&next) = flows.iter().find(|f| !ring.contains(f) && pin_net(**f, "in") == Some(out)) else { break };
            ring.push(next);
            cur = next;
        }
        layout.ring = ring;
    }

    // node temperatures at every frame
    let nt = res.time.len();
    let mut temp = Vec::with_capacity(nt);
    for k in 0..nt {
        let row: Vec<f32> = src
            .iter()
            .map(|s| {
                let v = match s {
                    Some(Src::Ch(i, off)) => res.data.get(*i).and_then(|d| d.get(k)).map(|v| v + off),
                    Some(Src::Fun(f)) => Some(f.eval(res.time[k])),
                    None => None,
                };
                v.filter(|x| x.is_finite()).unwrap_or(293.15) as f32
            })
            .collect();
        temp.push(row);
    }
    Some(ThermViz { layout, temp })
}

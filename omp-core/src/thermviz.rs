//! Visualization data of the heat transfer network, refrigeration loops and coolant loops on the
//! model map (Thermal view): every thermal, refrigeration, wired heat-interface and thermally-wired
//! FE solid component, with its interfaces, the connections between them, the recorded channels
//! that drive its glyph, the temperature of every thermal node (a group of wired heat interfaces)
//! at every frame, and the order of every coolant loop (Coolant Flow / Pump components chained from
//! outlet to inlet).

use crate::circuit::viz::route;
use crate::library::{self, Domain};
use crate::model::{FnSpec, Project};
use crate::refrig::is_refrig;
use crate::run::CaseResult;
use crate::thermal_net::{HeatNets, K0, is_thermal};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Serde helper for `Vec<Vec<f32>>` temperature matrices so non-finite values (`f32::NAN`, used
/// for nodes without a recorded temperature source) round-trip cleanly through JSON `null`.
mod temp_matrix_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(rows: &[Vec<f32>], s: S) -> Result<S::Ok, S::Error> {
        let opt_rows: Vec<Vec<Option<f32>>> =
            rows.iter().map(|r| r.iter().map(|&v| v.is_finite().then_some(v)).collect()).collect();
        opt_rows.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<f32>>, D::Error> {
        let opt_rows = Vec::<Vec<Option<f32>>>::deserialize(d)?;
        Ok(opt_rows.into_iter().map(|r| r.into_iter().map(|v| v.unwrap_or(f32::NAN)).collect()).collect())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ThermViz {
    pub layout: ThermLayout,
    /// per frame and thermal node: temperature [K] (`NaN` when no temperature source is recorded)
    #[serde(with = "temp_matrix_serde")]
    pub temp: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ThermLayout {
    pub comps: Vec<ThermGeo>,
    pub links: Vec<ThermLink>,
    /// name of every thermal node (its thermal mass, else its FE surface / first component)
    pub nets: Vec<String>,
    /// first coolant ring: Coolant Flow / Pump components (indices into `comps`) in flow order, starting at the pump
    pub ring: Vec<usize>,
    /// all independent coolant loops (indices into `comps`) in flow order
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rings: Vec<Vec<usize>>,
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
        "th_mass" | "th_pcm" | "th_pcm_slab" => "mass",
        "th_flow" if p_heat > 0.0 => "pump",
        "th_flow" => "pipe",
        "th_pump" | "hyd_pump" => "pump",
        "th_heat_pipe" => "heat_pipe",
        "th_conduction" => "conduction",
        "th_convection" | "th_moist_coil" | "convection_bc" => "convection",
        "th_radiation" | "th_s2s_enclosure" | "radiation_bc" => "radiation",
        "th_temperature" | "temperature_bc" => "fixed",
        "th_heat_source" | "th_reaction" | "heat_flux_bc" | "chem_reactor" => "source",
        "el_peltier" => "peltier",
        "ref_compressor" | "ref_pump" | "ref_turbine" => "ref_comp",
        "ref_condenser" => "ref_cond",
        "ref_evaporator" => "ref_evap",
        "ref_valve" => "ref_valve",
        "ref_receiver" | "ref_accumulator" => "ref_vessel",
        "ref_ihx" => "ref_ihx",
        "hyd_pipe" | "hyd_cold_plate" | "hyd_hx" => "pipe",
        "fe_solid" | "fe_shell" | "fe_line" => "fe_solid",
        "th_delphi" | "rom_thermal" | "echem_p2d_cell" | "echem_fuel_cell" | "echem_catalyst_brick"
        | "echem_dac_sorbent" => "device",
        _ => "device",
    }
}

/// Temperature channel name [K or °C] corresponding to `(kind, pin)`, if any.
pub fn pin_temp_channel(kind: &str, pin: &str) -> Option<&'static str> {
    match (kind, pin) {
        ("th_mass", _) | ("th_pcm", _) => Some("temperature"),
        ("th_pcm_slab", "a") => Some("temperature a-side"),
        ("th_pcm_slab", "b") => Some("temperature b-side"),
        ("th_pcm_slab", _) => Some("temperature (mean)"),
        ("th_delphi", _) => Some("temperature"),
        ("th_s2s_enclosure", _) => Some("surface temperature"),
        ("th_moist_coil", _) => Some("frost surface temperature"),
        ("th_conduction", "a") => Some("temperature a"),
        ("th_conduction", "b") => Some("temperature b"),
        ("th_convection", "surface") | ("th_radiation", "surface") => Some("surface temperature"),
        ("th_convection", "fluid") => Some("fluid temperature"),
        ("th_radiation", "env") => Some("environment temperature"),
        ("th_flow", "in") | ("th_pump", "in") => Some("temperature in"),
        ("th_flow", "out") | ("th_pump", "out") => Some("temperature out"),
        ("th_heat_pipe", "evap") => Some("evaporator temperature"),
        ("th_heat_pipe", "cond") => Some("condenser temperature"),
        ("th_heat_source", _) | ("th_reaction", _) => Some("temperature"),
        ("th_temperature", _) => None,
        ("temperature_bc", _) => Some("surface temperature (mean)"),
        ("heat_flux_bc", _) => Some("surface temperature (mean)"),
        ("convection_bc", _) => Some("surface temperature (mean)"),
        ("radiation_bc", _) => Some("surface temperature (mean)"),
        ("el_peltier", "hot") => Some("hot node temperature"),
        ("el_peltier", "cold") => Some("cold node temperature"),
        ("rom_thermal", "heat1") | ("rom_thermal", "heat") => Some("temperature 1"),
        ("rom_thermal", "heat2") => Some("temperature 2"),
        ("rom_thermal", "heat3") => Some("temperature 3"),
        ("rom_thermal", "heat4") => Some("temperature 4"),
        ("rom_thermal", "heat5") => Some("temperature 5"),
        ("rom_thermal", "heat6") => Some("temperature 6"),
        ("rom_thermal", "heat7") => Some("temperature 7"),
        ("rom_thermal", "heat8") => Some("temperature 8"),
        ("rom_thermal", _) => Some("temperature 1"),
        ("hyd_cold_plate", "in") => Some("inlet temperature"),
        ("hyd_cold_plate", "out") => Some("outlet temperature"),
        ("hyd_cold_plate", _) => Some("wall temperature"),
        ("hyd_pipe", "in") => Some("inlet temperature"),
        ("hyd_pipe", "out") => Some("outlet temperature"),
        ("hyd_pipe", _) => Some("temperature"),
        ("hyd_hx", "in") | ("hyd_hx", "in1") => Some("inlet temperature side 1"),
        ("hyd_hx", "out") | ("hyd_hx", "out1") => Some("outlet temperature side 1"),
        ("hyd_hx", "in2") => Some("inlet temperature side 2"),
        ("hyd_hx", "out2") => Some("outlet temperature side 2"),
        ("hyd_hx", _) => Some("inlet temperature side 1"),
        ("hyd_pump", "in") | ("hyd_turbine", "in") => Some("inlet temperature"),
        ("hyd_pump", "out") | ("hyd_turbine", "out") => Some("outlet temperature"),
        ("hyd_ambient", _) | ("hyd_tank", _) => Some("temperature"),
        ("echem_p2d_cell", _) => Some("cell temperature"),
        ("echem_fuel_cell", _) => Some("stack temperature"),
        ("echem_catalyst_brick", "out") | ("echem_catalyst_brick", "gas_out") => Some("outlet temperature"),
        ("echem_catalyst_brick", _) => Some("monolith temperature"),
        ("echem_dac_sorbent", _) => Some("bed temperature"),
        ("chem_reactor", "heat") => Some("wall temperature"),
        ("chem_reactor", _) => Some("T"),
        ("ref_compressor", "in") => Some("suction temperature"),
        ("ref_compressor", "out") => Some("discharge temperature"),
        ("ref_compressor", _) => None,
        ("ref_pump", "in") | ("ref_turbine", "in") => Some("inlet temperature"),
        ("ref_pump", "out") | ("ref_turbine", "out") => Some("outlet temperature"),
        ("ref_pump", _) | ("ref_turbine", _) => None,
        // refrigerant heat exchangers see the heat node as their secondary inlet / wall temperature
        ("ref_condenser" | "ref_evaporator", "heat") => Some("secondary inlet temperature"),
        ("ref_condenser" | "ref_evaporator", "out") => Some("refrigerant outlet temperature"),
        ("ref_condenser" | "ref_evaporator", "in") => None,
        ("ref_valve", "in") => Some("inlet temperature"),
        ("ref_valve", _) => None,
        ("ref_receiver" | "ref_accumulator", "in" | "out") => Some("temperature"),
        ("ref_ihx", _) => None,
        _ => None,
    }
}

/// Primary heat-flow / thermal-power channel name [W] corresponding to `kind`, if any.
pub fn comp_power_channel(kind: &str) -> Option<&'static str> {
    match kind {
        "th_mass" => Some("net heat input"),
        "th_pcm" => Some("net heat input"),
        "th_pcm_slab" => Some("heat flow a"),
        "th_delphi" => Some("heat flow"),
        "th_s2s_enclosure" => Some("heat flow"),
        "th_moist_coil" => Some("sensible heat"),
        "th_conduction" | "th_convection" | "th_radiation" | "th_heat_pipe" => Some("heat flow"),
        "th_heat_source" | "th_reaction" => Some("heat flow"),
        "th_temperature" => Some("heat flow out"),
        "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" => Some("heat flow into part"),
        "rom_thermal" => Some("net heat flow"),
        "hyd_cold_plate" => Some("heat to the liquid"),
        "hyd_pipe" => Some("heat from wall"),
        "hyd_hx" => Some("heat from side 1 to side 2"),
        "echem_p2d_cell" => Some("total heat"),
        "echem_fuel_cell" => Some("heat generation"),
        "echem_catalyst_brick" => Some("exotherm power"),
        "chem_reactor" => Some("wall heat flow"),
        "ref_condenser" => Some("heat rejected"),
        "ref_evaporator" => Some("heat absorbed"),
        "ref_ihx" => Some("heat flow"),
        "ref_compressor" => Some("shaft power"),
        "ref_pump" | "ref_turbine" => Some("shaft power"),
        "el_peltier" => Some("back-conduction heat flow"),
        _ => None,
    }
}

fn is_fe_thermal_part(kind: &str) -> bool {
    matches!(kind, "fe_solid" | "fe_shell" | "fe_line")
}

fn is_fe_thermal_bc(kind: &str) -> bool {
    matches!(kind, "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc")
}

fn is_echem_or_chem_thermal(kind: &str) -> bool {
    matches!(
        kind,
        "echem_p2d_cell" | "echem_fuel_cell" | "echem_catalyst_brick" | "echem_dac_sorbent" | "chem_reactor"
    )
}

/// Where the temperature of a thermal node is read from.
enum Src {
    /// channel index and offset to kelvin
    Ch(usize, f64),
    Fun(FnSpec),
}

/// Builds the thermal view of a finished case (every frame; static: initial and steady state; modal /
/// frequency: the base state). None for models without thermal, refrigeration, hydraulic-thermal,
/// electrochemistry-thermal or wired heat networks.
pub fn build(project: &Project, res: &CaseResult) -> Option<ThermViz> {
    let nt = res.sample_count();
    if nt < 1 {
        return None;
    }
    let has_heat_or_ref_conn = project.connections.iter().any(|con| {
        let touches_domain = |id: u32, iface: &str| {
            project.comp(id).is_some_and(|c| {
                library::interfaces_of(c)
                    .into_iter()
                    .any(|p| p.name == iface && matches!(p.domain, Domain::Heat | Domain::Refrigerant))
            })
        };
        touches_domain(con.a.comp, &con.a.interface) || touches_domain(con.b.comp, &con.b.interface)
    });
    let has_any_thermal = project.components.iter().any(|c| {
        is_thermal(&c.kind)
            || is_refrig(&c.kind)
            || crate::hyd::is_hyd(&c.kind)
            || crate::rom::couple::is_rom_thermal(&c.kind)
            || is_echem_or_chem_thermal(&c.kind)
            || is_fe_thermal_bc(&c.kind)
    }) || has_heat_or_ref_conn;
    if !has_any_thermal {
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
    let chan_prefix = |prefix: &str, name: &str| {
        res.channels.iter().position(|m| m.comp.starts_with(prefix) && m.name == name)
    };
    let mut src: Vec<Option<Src>> = (0..nn).map(|_| None).collect();
    for c in &project.components {
        let refrig = is_refrig(&c.kind);
        let thermal = is_thermal(&c.kind);
        let hyd = crate::hyd::is_hyd(&c.kind);
        let rom_th = crate::rom::couple::is_rom_thermal(&c.kind);
        let echem_chem = is_echem_or_chem_thermal(&c.kind);
        let fe_part = is_fe_thermal_part(&c.kind);
        let fe_bc = is_fe_thermal_bc(&c.kind);
        let pts = library::interface_points(c);
        let selected: Vec<(library::InterfaceDef, [f32; 2], [f32; 2], Option<usize>)> = if fe_part {
            let has_th_chan = res.channels.iter().any(|m| m.comp == c.name && m.name.contains("temperature"));
            let has_heat_net = (0..nn).any(|n| nets.fe[n].iter().any(|(id, _)| *id == c.id));
            if !has_th_chan && !has_heat_net {
                continue;
            }
            pts.into_iter()
                .filter_map(|(pd, pos, dir)| {
                    let net = (0..nn).find(|&n| nets.fe[n].iter().any(|(id, area)| *id == c.id && area == &pd.name));
                    if net.is_some() || pd.domain == Domain::Heat {
                        Some((pd, pos, dir, net))
                    } else {
                        None
                    }
                })
                .collect()
        } else if fe_bc {
            let has_bc_ch = res
                .channels
                .iter()
                .any(|m| m.comp == c.name && (m.name.contains("temperature") || m.name.contains("heat")));
            if !has_bc_ch {
                continue;
            }
            pts.into_iter().map(|(pd, pos, dir)| (pd, pos, dir, None)).collect()
        } else {
            let dom_pts: Vec<_> = pts
                .into_iter()
                .filter(|(pd, _, _)| {
                    pd.domain == Domain::Heat
                        || (refrig && pd.domain == Domain::Refrigerant)
                        || (hyd && pd.domain == Domain::Liquid)
                })
                .collect();
            if dom_pts.is_empty() {
                continue;
            }
            if !thermal
                && !refrig
                && !hyd
                && !rom_th
                && !echem_chem
                && !dom_pts.iter().any(|(pd, _, _)| pd.domain == Domain::Heat && nets.wired(c.id, &pd.name))
            {
                continue;
            }
            dom_pts
                .into_iter()
                .map(|(pd, pos, dir)| {
                    let net = if pd.domain == Domain::Heat {
                        nets.wired(c.id, &pd.name).then(|| nets.net(c.id, &pd.name)).flatten()
                    } else {
                        None
                    };
                    (pd, pos, dir, net)
                })
                .collect()
        };
        if selected.is_empty() {
            continue;
        }
        let p = crate::assemble::P { comp: c, project, case: res.case };
        let p_heat = if c.kind == "th_flow" { p.num("p_heat").unwrap_or(0.0) } else { 0.0 };
        let ci = layout.comps.len();
        let size = library::map_size(c);
        let mut pins = vec![];
        for (pd, pos, dir, net) in selected {
            // temperature source of the node this pin sits on
            if let Some(n) = net
                && src[n].is_none()
            {
                let offset_of = |i: usize| if res.channels[i].unit.contains('C') { K0 } else { 0.0 };
                let ch = if fe_part {
                    chan(&c.name, &format!("{} temperature mean", pd.name))
                        .or_else(|| chan(&c.name, "part temperature mean"))
                } else if c.kind == "th_s2s_enclosure" {
                    let pfx = format!("{} [", c.name);
                    chan_prefix(&pfx, "temperature").or_else(|| chan_prefix(&pfx, "surface temperature"))
                } else if c.kind == "th_delphi" {
                    let pfx = format!("{} [", c.name);
                    chan(&c.name, "temperature").or_else(|| chan_prefix(&pfx, "temperature a"))
                } else {
                    pin_temp_channel(&c.kind, &pd.name).and_then(|name| chan(&c.name, name))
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
        let sub_prefix = format!("{} [", c.name);
        let include_sub = matches!(c.kind.as_str(), "th_delphi" | "th_s2s_enclosure");
        let ch = res
            .channels
            .iter()
            .enumerate()
            .filter(|(_, m)| m.comp == c.name || (include_sub && m.comp.starts_with(&sub_prefix)))
            .map(|(i, m)| (m.name.clone(), i))
            .collect();
        index.insert(c.id, ci);
        let par = match c.kind.as_str() {
            "th_flow" => vec![("p_heat".to_string(), p_heat)],
            "th_pump" => vec![
                ("p_rated".to_string(), p.num("p_rated").unwrap_or(0.0)),
                ("heat_frac".to_string(), p.num("heat_frac").unwrap_or(1.0)),
            ],
            _ => vec![],
        };
        layout.comps.push(ThermGeo {
            name: c.name.clone(),
            kind: c.kind.clone(),
            role: role_of(&c.kind, p_heat).into(),
            pos: c.pos,
            size,
            pins,
            ch,
            par,
        });
    }
    if layout.comps.is_empty() {
        return None;
    }
    let map_paths = crate::layout_flow::conn_paths(project);
    for (ci, con) in project.connections.iter().enumerate() {
        let ka = (con.a.comp, con.a.interface.clone());
        let kb = (con.b.comp, con.b.interface.clone());
        let (Some(&(ca, ia, pa, da)), Some(&(cb, ib, pb, db))) = (interface_geo.get(&ka), interface_geo.get(&kb))
        else {
            continue;
        };
        let pts = if (con.auto_sides || con.ends.is_some())
            && let Some((mp, _, _)) = map_paths.get(ci).and_then(|o| o.as_ref())
            && mp.len() >= 2
        {
            mp.clone()
        } else if con.pts.is_empty() {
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
        let stream = [(ca, ia), (cb, ib)]
            .into_iter()
            .find(|(c, _)| matches!(layout.comps[*c].kind.as_str(), "th_flow" | "th_pump"))
            .map(|(c, p)| (c, layout.comps[c].pins[p].name == "out"));
        let net = layout.comps[ca].pins[ia].net.or(layout.comps[cb].pins[ib].net);
        layout.links.push(ThermLink { a: (ca, ia), b: (cb, ib), pts, net, stream });
    }
    layout.lo = [lo[0] - 30.0, lo[1] - 30.0];
    layout.hi = [hi[0] + 30.0, hi[1] + 30.0];

    // names of the thermal nodes: their thermal mass, else their FE surface or first component on them
    layout.nets = nets
        .members
        .iter()
        .enumerate()
        .map(|(n, m)| {
            let name = |id: u32| project.comp(id).map(|c| c.name.clone()).unwrap_or_default();
            if let Some((id, _)) = m.iter().find(|(id, _)| project.comp(*id).is_some_and(|c| c.kind == "th_mass")) {
                name(*id)
            } else if let Some((id, area)) = nets.fe.get(n).and_then(|v| v.first()) {
                format!("{}:{}", name(*id), area)
            } else {
                m.first().map(|(id, _)| name(*id)).unwrap_or_default()
            }
        })
        .collect();

    // coolant loops: chain streams from outlet to inlet, starting at pumps when present
    let flows: Vec<usize> =
        (0..layout.comps.len()).filter(|c| matches!(layout.comps[*c].kind.as_str(), "th_flow" | "th_pump")).collect();
    let pin_net = |c: usize, n: &str| layout.comps[c].pins.iter().find(|p| p.name == n).and_then(|p| p.net);
    let mut used = vec![false; layout.comps.len()];
    while let Some(start) = flows
        .iter()
        .copied()
        .find(|&c| !used[c] && layout.comps[c].role == "pump")
        .or_else(|| {
            flows.iter().copied().find(|&c| {
                !used[c]
                    && pin_net(c, "in")
                        .is_none_or(|inp| !flows.iter().any(|&o| !used[o] && pin_net(o, "out") == Some(inp)))
            })
        })
        .or_else(|| flows.iter().copied().find(|&c| !used[c]))
    {
        used[start] = true;
        let mut ring = vec![start];
        let mut cur = start;
        while let Some(out) = pin_net(cur, "out") {
            let Some(&next) = flows.iter().find(|&&f| !used[f] && pin_net(f, "in") == Some(out)) else { break };
            used[next] = true;
            ring.push(next);
            cur = next;
        }
        layout.rings.push(ring);
    }
    if let Some(first) = layout.rings.first() {
        layout.ring = first.clone();
    }

    // node temperatures at every frame (spill-safe; NaN when a node has no recorded temperature source)
    let mut temp = Vec::with_capacity(nt);
    for k in 0..nt {
        let t_k = res.time_at(k).unwrap_or(0.0);
        let row: Vec<f32> = src
            .iter()
            .map(|s| {
                let v = match s {
                    Some(Src::Ch(i, off)) => res.channel_at(*i, k).map(|v| v + off),
                    Some(Src::Fun(f)) => Some(f.eval(t_k)),
                    None => None,
                };
                v.filter(|x| x.is_finite()).map(|x| x as f32).unwrap_or(f32::NAN)
            })
            .collect();
        temp.push(row);
    }
    Some(ThermViz { layout, temp })
}
